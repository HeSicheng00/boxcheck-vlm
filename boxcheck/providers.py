"""Decision and VLM provider requests for box audits."""

import base64
import json
import time

from .questions import BOX_QUESTIONS

OPENAI_MODEL = "gpt-6-luna"
OPENAI_DECISIONS_API = "https://api.openai.com/v1/decisions"
OPENAI_CONTEXT_LIMIT = 1_050_000
OPENAI_LONG_CONTEXT = 272_000
USD_PER_TOKEN = 0.10 / 1_000_000
DEFECT_THRESHOLD = .80
GEMINI_MODEL = "gemini-decision-2"
GEMINI_DECISIONS_API = "https://generativelanguage.googleapis.com/v1beta/decisions"
GEMINI_CONTEXT_LIMIT = 262_144

MODEL = "gpt-6.1-terra"
ENDPOINT = "https://api.openai.com/v1/responses"
MAX_OUTPUT_TOKENS = 384
IMAGE_DIMENSION_LIMIT = 1024
FORMAT = {
    "type": "json_schema", "name": "box_verdict", "strict": True,
    "schema": {
        "type": "object", "properties": {name: {"type": "boolean"} for name in BOX_QUESTIONS},
        "required": list(BOX_QUESTIONS), "additionalProperties": False,
    },
}


def class_context(sample):
    text = (
        f"Proposed class: {sample['proposed_class']}\n"
        f"Class definition: {sample['class_description'] or 'No additional definition provided.'}"
    )
    guidelines = sample.get("guidelines")
    return f"{text}\nProject annotation guidelines: {guidelines}" if guidelines else text


def gemini_input_cost(usage):
    tokens = usage.get("total_input_tokens")
    return tokens * USD_PER_TOKEN if type(tokens) is int and tokens >= 0 else None


def openai_input_cost(usage):
    tokens = usage.get("input_tokens")
    if type(tokens) is not int or tokens < 0:
        return None
    details = usage.get("input_tokens_details", {})
    if not isinstance(details, dict):
        return None
    cached = details.get("cached_tokens", 0)
    written = details.get("cache_write_tokens", 0)
    if any(type(count) is not int or count < 0 for count in (cached, written)) or cached + written > tokens:
        return None
    weighted = tokens - cached - written + cached * 0.10 + written * 1.25
    return weighted * USD_PER_TOKEN * (2 if tokens > OPENAI_LONG_CONTEXT else 1)


def payload(sample, image):
    question = "\n\n".join(f"{name}: {prompt}" for name, prompt in BOX_QUESTIONS.items())
    data = base64.b64encode(image).decode("ascii")
    return {
        "model": MODEL, "store": False, "service_tier": "default",
        "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": f"data:{sample['image_mime']};base64,{data}", "detail": "high"},
            {"type": "input_text", "text": f"{class_context(sample)}\n\n{question}"},
        ]}],
        "reasoning": {"effort": "low"}, "max_output_tokens": MAX_OUTPUT_TOKENS,
        "text": {"format": FORMAT}, "prompt_cache_options": {"mode": "explicit"},
    }


def parse_response(body):
    result = {"model": body.get("model"), "usage": body.get("usage") or {}}
    if body.get("status") != "completed":
        return {**result, "error": "incomplete_response"}
    parts = [
        part for item in body.get("output", []) if item.get("type") == "message"
        for part in item.get("content", [])
    ]
    if any(part.get("type") == "refusal" for part in parts):
        return {**result, "error": "refusal"}
    try:
        decoded = json.loads("".join(part["text"] for part in parts if part.get("type") == "output_text"))
    except (ValueError, KeyError, TypeError):
        return {**result, "error": "invalid_verdict"}
    if isinstance(decoded, dict) and set(decoded) == BOX_QUESTIONS.keys() and all(
        type(value) is bool for value in decoded.values()
    ):
        return {**result, "checks": decoded}
    return {**result, "error": "invalid_verdict"}


def list_price(usage):
    input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
    if any(type(value) is not int or value < 0 for value in (input_tokens, output_tokens)):
        return None
    details = usage.get("input_tokens_details") or {}
    if not isinstance(details, dict):
        return None
    cached = details.get("cached_tokens", 0)
    writes = details.get("cache_write_tokens", 0)
    if any(type(value) is not int or value < 0 for value in (cached, writes)) or cached + writes > input_tokens:
        return None
    price_input = input_tokens - cached - writes + cached * 0.05 + writes * 1.25
    price_output = output_tokens * 5
    if input_tokens > OPENAI_LONG_CONTEXT:
        price_input *= 2
        price_output *= 1.5
    return (price_input + price_output) / 1_000_000


def decision_payload(stage, sample, image):
    encoded = base64.b64encode(image).decode("ascii")
    mime = sample["image_mime"]
    context = class_context(sample)
    if stage == "gemini":
        return {
            "model": GEMINI_MODEL,
            "input": [{"type": "image", "data": encoded, "mime_type": mime, "resolution": "high"},
                      {"type": "text", "text": context}],
            "questions": {name: {"type": "noul", "instructions": prompt} for name, prompt in BOX_QUESTIONS.items()},
        }
    return {
        "model": OPENAI_MODEL,
        "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": f"data:{mime};base64,{encoded}", "detail": "high"},
            {"type": "input_text", "text": context},
        ]}],
        "questions": [{"type": "predicate", "name": name, "instructions": prompt}
                      for name, prompt in BOX_QUESTIONS.items()],
        "prompt_cache_options": {"mode": "explicit"},
    }


def parse_decision(body, stage):
    answers = body.get("answers")
    if stage == "luna" and isinstance(answers, list):
        indexed = {}
        for answer in answers:
            if isinstance(answer, dict) and isinstance(answer.get("name"), str):
                name = answer["name"]
                indexed[name] = {"type": "duplicate"} if name in indexed else answer
        answers = indexed
    if not isinstance(answers, dict):
        answers = {}
    kind, field = ("noul", "noul") if stage == "gemini" else ("predicate", "probability")
    scores, errors = {}, {}
    for name in BOX_QUESTIONS:
        answer = answers.get(name)
        if answer is None:
            errors[name] = "missing_answer"
            continue
        answer_type = answer.get("type") if isinstance(answer, dict) else None
        if answer_type in ("refusal", "duplicate"):
            errors[name] = answer_type
            continue
        value = answer.get(field) if answer_type == kind else None
        if type(value) not in (int, float) or not 0 <= value <= 1:
            errors[name] = "invalid_probability"
            continue
        scores[name] = {"p_defect": value, "confidence": answer.get("confidence")}
    return {"model": body.get("model"), "usage": body.get("usage") or {}, "scores": scores, "errors": errors}


def defect_flags(decision):
    return tuple(name for name, result in decision.get("scores", {}).items()
                 if result["p_defect"] >= DEFECT_THRESHOLD)


def request_stage(session, key, stage, sample, image):
    import requests

    url, headers = {
        "terra": (ENDPOINT, {"Authorization": f"Bearer {key}"}),
        "luna": (OPENAI_DECISIONS_API, {"Authorization": f"Bearer {key}"}),
        "gemini": (GEMINI_DECISIONS_API, {"x-goog-api-key": key}),
    }[stage]
    start = time.perf_counter()
    body = payload(sample, image) if stage == "terra" else decision_payload(stage, sample, image)
    try:
        response = session.post(url, json=body, headers=headers, timeout=(10, 60 if stage == "terra" else 45),
                                allow_redirects=False)
        if response.status_code == 200:
            data = response.json()
            result = parse_response(data) if stage == "terra" else parse_decision(data, stage)
            if stage == "gemini" and not result["model"]:
                result["model"] = body["model"]
        else:
            result = {"error": f"http_{response.status_code}"}
            try:
                error = response.json().get("error", {})
                code = error.get("code") or error.get("status") or error.get("type")
                if isinstance(code, str) and len(code) <= 64 and code.isascii() and code.replace("_", "").isalnum():
                    result["provider_status"] = code
            except (AttributeError, ValueError):
                pass
    except requests.Timeout:
        result = {"error": "timeout"}
    except (requests.RequestException, ValueError, AttributeError, TypeError):
        result = {"error": "transport_or_decode_error"}
    return {**result, "id": sample["id"], "elapsed_ms": round((time.perf_counter() - start) * 1000)}
