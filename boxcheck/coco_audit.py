"""Run or resume joint box checks and record provider stages."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

from . import providers

FATAL = {"http_400", "http_401", "http_402", "http_403", "http_404", "http_429"}
INPUT_RESERVE = 4096
TERRA_ESTIMATE = (INPUT_RESERVE * 2 + providers.MAX_OUTPUT_TOKENS * 7.5) / 1_000_000
LUNA_ESTIMATE = INPUT_RESERVE * .2 / 1_000_000
TERRA_HARD = (providers.OPENAI_CONTEXT_LIMIT * 2 + providers.MAX_OUTPUT_TOKENS * 7.5) / 1_000_000
LUNA_HARD = providers.OPENAI_CONTEXT_LIMIT * .2 / 1_000_000
RUN_CAP = 10.0


class AuditStopped(ValueError):
    """A run-wide issue paused further model calls."""


def stage_cost(stage, result):
    usage = result.get("usage")
    if not isinstance(usage, dict):
        return None
    return providers.openai_input_cost(usage) if stage == "luna" else providers.list_price(usage)


def estimate(mode, boxes):
    return 0 if mode == "mock" else boxes * (TERRA_ESTIMATE + (LUNA_ESTIMATE if mode == "luna-terra" else 0))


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
            total += price if price is not None else (LUNA_HARD if stage == "luna" else TERRA_HARD)
        return total

    def call(self, box, stage, send):
        identity = (box, stage)
        if identity in self.results:
            return self.results[identity]
        ceiling = LUNA_HARD if stage == "luna" else TERRA_HARD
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
        usage = result.get("usage")
        tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
        if type(tokens) is int and tokens > INPUT_RESERVE:
            raise AuditStopped("Actual token usage exceeded the preflight reserve. Recalculate before resuming.")
        return result


def question(guidelines):
    base = providers.openai_questions()[1]["instructions"]
    return f"{base}\n\nProject annotation guidelines: {guidelines}" if guidelines else base


def model_case(item, guidelines):
    case = {"id": item["key"], "proposed_class": item["label"], "class_description": item["class_description"],
            "question": question(guidelines), "image_mime": "image/jpeg"}
    if len(json.dumps(case, ensure_ascii=False).encode("utf-8")) > 2048:
        raise ValueError(f"English class context or rules exceed the preflight text limit for {item['key']}.")
    return case


def case_result(mode, request):
    luna = request("luna") if mode == "luna-terra" else None
    probability = luna.get("p_defect") if luna is not None else None
    if probability is not None and probability >= providers.DEFECT_THRESHOLD:
        return {"status": "defect", "source": luna.get("model") or providers.OPENAI_MODEL,
                "route": "luna_high_defect", "luna_probability": probability}
    route = "terra_only" if luna is None else "luna_failed" if probability is None else "terra_review"
    terra = request("terra")
    verdict = terra.get("defect")
    status = ("defect" if verdict else "pass") if type(verdict) is bool else "unresolved"
    return {"status": status, "source": terra.get("model") or providers.MODEL, "route": route,
            "luna_probability": probability, "reason": terra.get("error")}


def run_items(batch, mode, assets_root, output, fingerprint, cases, mock_results, session=None, key=None):
    with contextmanager_sqlite(output / ".audit.sqlite3") as connection:
        journal = Journal(connection, fingerprint)
        stopped = None
        for item in batch["items"]:
            if item["status"] != "pending":
                continue
            identifier = item["key"]
            if mode == "mock":
                status, reason = mock_results.get(identifier, ("pass", "Scripted mock verdict."))
                item.update(status=status, source="mock", route="mock", reason=reason)
                continue
            if stopped is not None:
                item.update(status="unresolved", route="not_requested", reason="Run paused before this candidate.")
                continue
            image = (assets_root / Path(item["crop"])).read_bytes()
            case = cases[identifier]

            def request(stage):
                send = providers.request_probability if stage == "luna" else providers.request_verdict
                return journal.call(identifier, stage, lambda: send(session, key, case, image))

            try:
                item.update(case_result(mode, request))
            except AuditStopped as exc:
                item.update(status="unresolved", route="run_paused", reason=str(exc))
                stopped = str(exc)
            item["stages"] = {name: journal.results[identifier, name] for name in ("luna", "terra")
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
