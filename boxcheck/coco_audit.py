"""Route box checks and persist each provider attempt."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

from . import providers

FATAL = {"http_400", "http_401", "http_402", "http_403", "http_404", "http_413", "http_429"}
INPUT_RESERVE = 4096
STAGE_ESTIMATES = {
    "terra": (INPUT_RESERVE * 2 + providers.MAX_OUTPUT_TOKENS * 7.5) / 1_000_000,
    "luna": INPUT_RESERVE * .20 / 1_000_000,
    "gemini": INPUT_RESERVE * providers.USD_PER_TOKEN,
}
HARD_LIMITS = {
    "terra": (providers.OPENAI_CONTEXT_LIMIT * 2 + providers.MAX_OUTPUT_TOKENS * 7.5) / 1_000_000,
    "luna": providers.OPENAI_CONTEXT_LIMIT * .20 / 1_000_000,
    "gemini": providers.GEMINI_CONTEXT_LIMIT * providers.USD_PER_TOKEN,
}
DECISION_STAGES = {"luna-terra": "luna", "gemini-terra": "gemini"}
MODEL_IDS = {"terra": providers.MODEL, "luna": providers.OPENAI_MODEL, "gemini": providers.GEMINI_MODEL}
RUN_CAP = 10.0


class AuditStopped(ValueError):
    """A run-wide issue paused further model calls."""


def stage_cost(stage, result):
    usage = result.get("usage")
    if not isinstance(usage, dict):
        return None
    pricing = {"luna": providers.openai_input_cost, "gemini": providers.gemini_input_cost,
               "terra": providers.list_price}
    return pricing[stage](usage)


def input_tokens(stage, result):
    usage = result.get("usage")
    field = "total_input_tokens" if stage == "gemini" else "input_tokens"
    return usage.get(field) if isinstance(usage, dict) else None


def estimate(mode, boxes):
    if mode == "mock":
        return 0
    return boxes * (STAGE_ESTIMATES["terra"] + STAGE_ESTIMATES.get(DECISION_STAGES.get(mode), 0))


@contextmanager
def run_lock(output):
    with (output / ".run.lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        try:
            import msvcrt
        except ImportError:
            import fcntl

            acquire = lambda: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            acquire = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            acquire()
        except OSError as exc:
            raise AuditStopped("An audit is already using this directory.") from exc
        yield


class Journal:
    def __init__(self, connection, fingerprint):
        self.db = connection
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY, fingerprint TEXT NOT NULL)")
            self.db.execute("CREATE TABLE IF NOT EXISTS stage (box TEXT, name TEXT, result TEXT, PRIMARY KEY (box, name))")
            identity = self.db.execute("SELECT fingerprint FROM run WHERE id = 1").fetchone()
            if identity is not None and identity[0] != fingerprint:
                raise ValueError("This output directory belongs to different inputs or settings. Use a new directory.")
            self.db.execute("INSERT OR IGNORE INTO run VALUES (1, ?)", (fingerprint,))
        self.results = {(box, stage): json.loads(result) if result else {"error": "interrupted"}
                        for box, stage, result in self.db.execute("SELECT box, name, result FROM stage")}

    def known_cost(self):
        prices = [stage_cost(stage, result) for (_, stage), result in self.results.items()]
        return sum(cost for cost in prices if cost is not None), prices.count(None)

    def reserved_cost(self):
        total = 0.0
        for (_, stage), result in self.results.items():
            price = stage_cost(stage, result)
            total += price if price is not None else HARD_LIMITS[stage]
        return total

    def call(self, box, stage, send):
        identity = (box, stage)
        if identity in self.results:
            return self.results[identity]
        ceiling = HARD_LIMITS[stage]
        if self.reserved_cost() + ceiling > RUN_CAP:
            raise AuditStopped("The next request could exceed the $10 run ceiling.")
        with self.db:
            self.db.execute("INSERT INTO stage VALUES (?, ?, NULL)", identity)
        result = send()
        result["estimated_usd"] = stage_cost(stage, result)
        with self.db:
            self.db.execute("UPDATE stage SET result = ? WHERE box = ? AND name = ?", (json.dumps(result), *identity))
        self.results[identity] = result
        if result.get("error") in FATAL:
            raise AuditStopped(f"Provider returned {result['error']}. Resolve it before resuming.")
        tokens = input_tokens(stage, result)
        if type(tokens) is int and tokens > INPUT_RESERVE:
            raise AuditStopped("Actual token usage exceeded the preflight reserve. Recalculate before resuming.")
        return result


def model_case(item, guidelines):
    case = {"id": item["key"], "proposed_class": item["label"], "class_description": item["class_description"],
            "guidelines": guidelines, "image_mime": "image/jpeg"}
    if len(json.dumps(case, ensure_ascii=False).encode("utf-8")) > 2048:
        raise ValueError(f"English class context or rules exceed the preflight text limit for {item['key']}.")
    return case


def case_result(mode, request, *, models=MODEL_IDS):
    first = DECISION_STAGES.get(mode)
    if first:
        result = request(first)
        flags = providers.defect_flags(result)
        if flags:
            return {"status": "defect", "source": result.get("model") or models[first], "route": "decision_flag",
                    "checks": {name: "defect" if name in flags else "unreviewed" for name in providers.BOX_QUESTIONS}}
    terra = request("terra")
    verdicts = terra.get("checks")
    if verdicts is None:
        checks = dict.fromkeys(providers.BOX_QUESTIONS, "unresolved")
        status = "unresolved"
    else:
        checks = {name: "defect" if verdicts[name] else "pass" for name in providers.BOX_QUESTIONS}
        status = "defect" if any(verdicts.values()) else "pass"
    return {"status": status, "source": terra.get("model") or models["terra"],
            "route": "terra_review" if first else "terra_only", "checks": checks, "reason": terra.get("error")}


def run_items(batch, mode, assets_root, output, fingerprint, cases, mock_results, session=None, keys=None):
    with contextmanager_sqlite(output / ".audit.sqlite3") as connection:
        journal = Journal(connection, fingerprint)
        stopped = None
        for item in batch["items"]:
            if item["status"] != "pending":
                continue
            identifier = item["key"]
            if mode == "mock":
                status, reason, checks = mock_results.get(
                    identifier, ("pass", "Scripted mock verdict.", dict.fromkeys(providers.BOX_QUESTIONS, "pass")),
                )
                item.update(status=status, checks=checks, source="mock", route="mock", reason=reason)
                continue
            if stopped is not None:
                item.update(status="unresolved", checks=dict.fromkeys(providers.BOX_QUESTIONS, "unresolved"),
                            route="not_requested", reason="Run paused before this candidate.")
                continue
            image = (assets_root / Path(item["crop"])).read_bytes()
            case = cases[identifier]

            def request(stage):
                return journal.call(identifier, stage,
                                    lambda: providers.request_stage(session, keys[stage], stage, case, image))

            try:
                item.update(case_result(mode, request))
            except AuditStopped as exc:
                item.update(status="unresolved", checks=dict.fromkeys(providers.BOX_QUESTIONS, "unresolved"),
                            route="run_paused", reason=str(exc))
                stopped = str(exc)
            item["stages"] = {name: journal.results[identifier, name] for name in MODEL_IDS
                              if (identifier, name) in journal.results}
        price, unknown = journal.known_cost()
        return {"known_usd": price, "unpriced_calls": unknown, "requests": len(journal.results)}, stopped


@contextmanager
def contextmanager_sqlite(path):
    connection = sqlite3.connect(path)
    try:
        yield connection
    finally:
        connection.close()
