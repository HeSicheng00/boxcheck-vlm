"""Write a browsable local audit report and its JSON counterpart."""

from collections import Counter
from html import escape
import json

STATUSES = {"defect": "Flagged", "unresolved": "Unresolved", "invalid": "Invalid input", "pass": "Passed", "skipped": "Skipped"}
CHECK_LABELS = {"identity": "Identity", "fit": "Box fit"}
CHECK_VERDICTS = {**STATUSES, "unreviewed": "Not reviewed"}


def html(value):
    return escape(str(value)) if value is not None else ""


def preview(path, alt):
    return f'<img src="{html(path)}" alt="{html(alt)}" loading="lazy">' if path else '<span class="empty">No preview</span>'


def card(item):
    status = item["status"]
    label = item["label"] or "Unknown class"
    display_id = item["annotation_id"] if item["annotation_id"] is not None else item["prediction_id"] or item["key"]
    details = [f"Image {item['image_id']} · Box {display_id}"]
    if item.get("number"):
        details.append(f"Frame marker {item['number']}")
    if item["score"] is not None:
        details.append(f"Detector score {item['score']}")
    if item.get("source"):
        details.append(item["source"])
    if item.get("route") and item["route"] != item.get("source"):
        details.append(item["route"].replace("_", " "))
    for stage, outcome in item.get("stages", {}).items():
        if outcome.get("error"):
            details.append(f"{stage}: {outcome['error']}")
    first = next((outcome for stage, outcome in item.get("stages", {}).items() if stage in {"luna", "gemini"}), {})
    checks = []
    for name, verdict in item.get("checks", {}).items():
        score = first.get("scores", {}).get(name)
        error = first.get("errors", {}).get(name)
        subtitle = f" · score {score['p_defect']:.3f}" if score else f" · {error.replace('_', ' ')}" if error else ""
        checks.append(f'<li><strong>{CHECK_LABELS[name]}</strong> {CHECK_VERDICTS[verdict]}{html(subtitle)}</li>')
    check_list = f'<ul class="checks">{"".join(checks)}</ul>' if checks else ""
    title = f"{label} · {item.get('file_name') or 'Unknown image'}"
    return (
        f'<article data-status="{status}" data-label="{html(label)}">'
        f'<div class="card-head"><div><h2>{html(title)}</h2><p>{html(" · ".join(details))}</p></div>'
        f'<span class="badge {status}">{STATUSES[status]}</span></div>{check_list}'
        '<div class="evidence">'
        f'<figure>{preview(item.get("frame"), "Full frame with numbered boxes")}<figcaption>Full frame</figcaption></figure>'
        f'<figure>{preview(item.get("crop"), "Crop with the candidate box outlined")}<figcaption>Candidate crop</figcaption></figure>'
        f'</div><p class="reason">{html(item.get("reason"))}</p></article>'
    )


def write_report(output, batch, mode, bill, stopped):
    items = batch["items"]
    counts = Counter(item["status"] for item in items)
    tokens = dict.fromkeys(("input_tokens", "output_tokens"), 0)
    for item in items:
        for name, stage in item.get("stages", {}).items():
            usage = stage.get("usage")
            if isinstance(usage, dict):
                for field in tokens:
                    count = usage.get(f"total_{field}" if name == "gemini" else field)
                    if type(count) is int:
                        tokens[field] += count
    summary = {"images": len(batch["frames"]), "boxes": len(items), "outcomes": dict(counts), **bill, **tokens}
    data = {"schema_version": 2, "mode": mode, "summary": summary, "stopped": stopped, **batch}
    report_json = output / "report.json"
    temp = report_json.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(report_json)
    banner = "Offline demonstration · Scripted mock verdicts" if mode == "mock" else f"COCO {batch['source']} · {mode}"
    report_cost = f"${bill['known_usd']:.4f}"
    if bill["unpriced_calls"]:
        report_cost += f" + {bill['unpriced_calls']} unpriced"
    summary_cards = [
        ("Images", summary["images"]), ("Candidate boxes", summary["boxes"]), ("Flagged", counts["defect"]),
        ("Unresolved", counts["unresolved"]), ("Invalid / skipped", counts["invalid"] + counts["skipped"]),
        ("Known model cost", report_cost),
    ]
    tiles = "".join(f'<div><strong>{html(value)}</strong><span>{html(label)}</span></div>' for label, value in summary_cards)
    states = "".join(f'<option value="{key}">{label}</option>' for key, label in STATUSES.items())
    labels = sorted({item["label"] or "Unknown class" for item in items})
    categories = "".join(f'<option>{html(label)}</option>' for label in labels if isinstance(label, str))
    priority = {status: number for number, status in enumerate(STATUSES)}
    cards = "".join(card(item) for item in sorted(items, key=lambda item: priority[item["status"]]))
    frame_errors = [f"{frame['file_name'] or frame['image_id']} · {frame['error']}" for frame in batch["frames"] if "error" in frame]
    notices = "".join(f"<li>{html(message)}</li>" for message in ([stopped] if stopped else []) + frame_errors)
    warning = f'<details class="notice" open><summary>Input and run notices</summary><ul>{notices}</ul></details>' if notices else ""
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Audit report · boxcheck-vlm</title><style>{CSS}</style>
<body><main>
<header><div><a class="brand" href="index.html">boxcheck<span>-vlm</span></a><h1>Detection audit</h1><p>{html(banner)}</p></div>
<a class="export" href="report.json">Open JSON ↗</a></header>
<section class="summary" aria-label="Run summary">{tiles}</section>
<p class="usage">{bill['requests']:,} model requests · {tokens['input_tokens']:,} reported input tokens · {tokens['output_tokens']:,} reported output tokens</p>
{warning}
<section class="filters"><label>Status <select id="status"><option value="">All statuses</option>{states}</select></label>
<label>Category <select id="category"><option value="">All categories</option>{categories}</select></label>
<output id="shown" aria-live="polite">{len(items)} of {len(items)} boxes</output></section>
<section id="boxes" aria-label="Candidate boxes">{cards}</section>
<p id="no-results" {'hidden' if items else ''}>No boxes match the selected filters.</p>
</main><script>{SCRIPT}</script></body></html>"""
    (output / "index.html").write_text(page, encoding="utf-8")


CSS = """
:root{color-scheme:light;--paper:#f5f4ee;--panel:#fffefa;--ink:#183329;--mute:#4d6257;--line:#d9e2d9;--accent:#ba5d32}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:34px 34px 60px}header,.card-head,.filters{display:flex;justify-content:space-between;gap:16px;align-items:center}
.checks{list-style:none;padding:0;margin:10px 0 14px;display:flex;flex-wrap:wrap;gap:8px}
.checks li{padding:4px 9px;border:1px solid var(--line);border-radius:6px}.checks strong{margin-right:5px}
.brand{font-weight:750;text-decoration:none;color:inherit}.brand span{color:var(--accent)}h1{font-size:52px;line-height:1.05;letter-spacing:-.055em;margin:13px 0 6px}
p{margin:0;color:var(--mute)}.export{border:1px solid var(--line);border-radius:7px;padding:9px 13px;color:var(--ink);font-weight:600;text-decoration:none;white-space:nowrap}
.summary{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:26px 0 20px}.summary div{background:var(--panel);border:1px solid var(--line);padding:13px;border-radius:8px}
.summary strong,.summary span{display:block}.summary strong{font-size:23px;letter-spacing:-.03em}.summary span{color:var(--mute);font-size:12px}
.filters{justify-content:flex-start;margin:18px 0}.filters label{display:flex;align-items:center;gap:8px;font-weight:650}.filters output{margin-left:auto;color:var(--mute)}
select{padding:7px 11px;border:1px solid var(--line);border-radius:6px;background:white;color:var(--ink);font:inherit;max-width:190px}
article,.notice{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:17px;margin-bottom:14px}.card-head{margin-bottom:12px}
h2{font-size:21px;letter-spacing:-.02em;margin:0 0 3px}.card-head p,.reason{font-size:13px}.badge{border-radius:20px;padding:4px 11px;font-weight:700;white-space:nowrap;font-size:12px}
.defect{color:#8d351d;background:#ffe6d8}.unresolved,.invalid{color:#775308;background:#f9edcb}.pass{color:#2d634b;background:#e0f0e4}.skipped{background:#eeeae1}
.evidence{display:grid;grid-template-columns:1.6fr 1fr;gap:12px}figure{margin:0;overflow:hidden;min-width:0}figure img,.empty{display:block;width:100%;height:220px;object-fit:contain;background:#e5e5dc;border-radius:6px}
figcaption{font-size:12px;color:var(--mute);margin-top:5px}.empty{display:grid;place-items:center;color:var(--mute)}.reason:not(:empty){margin-top:8px}
[hidden]{display:none!important}@media(max-width:720px){main{padding:22px 15px}.summary{grid-template-columns:repeat(2,1fr)}.filters{flex-wrap:wrap}.filters output{margin-left:0}h1{font-size:42px}.evidence{grid-template-columns:1fr}figure img,.empty{height:175px}}
"""

SCRIPT = """
const statusFilter = document.querySelector('#status');
const categoryFilter = document.querySelector('#category');
const cards = Array.from(document.querySelectorAll('article'));
function filter() {
  let shown = 0;
  for (const card of cards) {
    card.hidden = Boolean((statusFilter.value && statusFilter.value !== card.dataset.status) ||
                          (categoryFilter.value && categoryFilter.value !== card.dataset.label));
    if (!card.hidden) shown++;
  }
  document.querySelector('#shown').textContent = `${shown} of ${cards.length} boxes`;
  document.querySelector('#no-results').hidden = shown !== 0;
}
statusFilter.addEventListener('change', filter);
categoryFilter.addEventListener('change', filter);
"""
