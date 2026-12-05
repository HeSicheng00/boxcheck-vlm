"""Shared OpenAI request formats used by the CLI and the benchmark."""
import base64
import json
import time

OPENAI_MODEL = "gpt-6-luna"
OPENAI_DECISIONS_API = "https://api.openai.com/v1/decisions"
OPENAI_CONTEXT_LIMIT = 1_050_000
OPENAI_LONG_CONTEXT = 272_000
USD_PER_TOKEN = 0.10 / 1_000_000
DEFECT_THRESHOLD = .80
QUESTION = "Does the proposed object-detection annotation have a defect?"
QUESTIONS = {
    "baseline": {"type": "noul", "instructions": QUESTION},
    "criteria": {
        "type": "noul",
        "instructions": QUESTION,
        "criteria": {
            "true_description": (
                "The outlined box marks background, targets a different object or instance than the proposed class, "
                "or visibly cuts off a substantial part of the target's visible extent, is shifted away from it, "
                "or encloses substantial unnecessary space. Judge the outlined region, not other objects in the crop."
            ),
            "false_description": (
                "The outlined box identifies an instance of the proposed class and reasonably encloses its visible "
                "extent. Accept minor edge differences. Ignore off-box objects unless they show that the box is "
                "misplaced. Do not infer unseen parts behind occlusion or beyond the image edge."
            ),
        },
    },
}

MODEL = "gpt-6.1-terra"
ENDPOINT = "https://api.openai.com/v1/responses"
MAX_OUTPUT_TOKENS = 256
IMAGE_DIMENSION_LIMIT = 1024
ESTIMATED_INPUT_CEILING = 20_000
FORMAT = {
    "type": "json_schema", "name": "box_verdict", "strict": True,
    "schema": {
        "type": "object", "properties": {"defect": {"type": "boolean"}},
        "required": ["defect"], "additionalProperties": False,
    },
}


def class_context(sample):
    return (
        f"Proposed class: {sample['proposed_class']}\n"
        f"Class definition: {sample['class_description'] or 'No additional definition provided.'}"
    )


def openai_questions():
    criteria = QUESTIONS["criteria"]["criteria"]
    return [
        {"type": "predicate", "name": "baseline", "instructions": QUESTION},
        {"type": "predicate", "name": "criteria", "instructions": (
            f"{QUESTION}\n\nYes: {criteria['true_description']}\nNo: {criteria['false_description']}"
        )},
    ]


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
    question = sample.get("question", openai_questions()[1]["instructions"])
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
    if isinstance(decoded, dict) and set(decoded) == {"defect"} and type(decoded["defect"]) is bool:
        return {**result, "defect": decoded["defect"]}
    return {**result, "error": "invalid_verdict"}


def list_price(usage):
    input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
    if any(type(value) is not int or value < 0 for value in (input_tokens, output_tokens)):
        return None
    details = usage.get("input_tokens_details") or {}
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


def request_verdict(session, key, sample, image):
    import requests

    start = time.perf_counter()
    try:
        response = session.post(
            ENDPOINT, json=payload(sample, image), headers={"Authorization": f"Bearer {key}"},
            timeout=(10, 60), allow_redirects=False,
        )
        if response.status_code != 200:
            result = {"error": f"http_{response.status_code}"}
            try:
                error = response.json().get("error", {})
                code = error.get("code") or error.get("type")
                if isinstance(code, str) and len(code) <= 64 and code.isascii() and code.replace("_", "").isalnum():
                    result["provider_status"] = code
            except (AttributeError, ValueError):
                pass
        else:
            result = parse_response(response.json())
    except requests.Timeout:
        result = {"error": "timeout"}
    except (requests.RequestException, ValueError, AttributeError, TypeError):
        result = {"error": "transport_or_decode_error"}
    return {**result, "id": sample["id"], "elapsed_ms": round((time.perf_counter() - start) * 1000)}


def request_probability(session, key, sample, image):
    import requests

    start = time.perf_counter()
    encoded = base64.b64encode(image).decode("ascii")
    criterion = openai_questions()[1]
    if "question" in sample:
        criterion["instructions"] = sample["question"]
    body = {
        "model": OPENAI_MODEL,
        "input": [{"role": "user", "content": [
            {"type": "input_image", "detail": "high", "image_url": f"data:image/jpeg;base64,{encoded}"},
            {"type": "input_text", "text": class_context(sample)},
        ]}],
        "questions": [criterion], "prompt_cache_options": {"mode": "explicit"},
    }
    try:
        response = session.post(OPENAI_DECISIONS_API, json=body, headers={"Authorization": f"Bearer {key}"},
                                timeout=(10, 45), allow_redirects=False)
        result = {"error": f"http_{response.status_code}"} if response.status_code != 200 else parse_probability(response.json())
    except requests.Timeout:
        result = {"error": "timeout"}
    except (requests.RequestException, ValueError, AttributeError, TypeError):
        result = {"error": "transport_or_decode_error"}
    return {**result, "elapsed_ms": round((time.perf_counter() - start) * 1000)}


def parse_probability(body):
    provider_result = {"model": body.get("model"), "usage": body.get("usage") or {}}
    answers = body.get("answers", [])
    matched = [answer for answer in answers if isinstance(answer, dict) and answer.get("name") == "criteria"]
    if len(matched) != 1:
        return {**provider_result, "error": "missing_or_duplicate_answer"}
    answer = matched[0]
    if answer.get("type") == "refusal":
        return {**provider_result, "error": "refusal"}
    probability = answer.get("probability")
    if answer.get("type") != "predicate" or type(probability) not in (int, float) or not 0 <= probability <= 1:
        return {**provider_result, "error": "invalid_probability"}
    return {**provider_result, "p_defect": probability}
