"""Sample-exact validation shared with the isolated worker (stdlib only)."""

MAX_SAMPLES = 560_000
SAMPLE_RATE = 16_000


def validate_bounds(bounds: list, total_samples: int) -> None:
    if not bounds or total_samples <= 0:
        raise ValueError("Cohere requires nonempty audio and a complete chunk plan")
    cursor = 0
    for pair in bounds:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Invalid Cohere sample bounds")
        start, end = pair
        if type(start) is not int or type(end) is not int:
            raise ValueError("Cohere bounds must be integer sample indices")
        if start != cursor or not 0 < end - start <= MAX_SAMPLES or end > total_samples:
            raise ValueError("Cohere chunks must cover audio contiguously and stay <=35 seconds")
        cursor = end
    if cursor != total_samples:
        raise ValueError("Cohere plan does not cover the entire source")


def validate_result(result, count):
    if not isinstance(result, dict):
        raise ValueError("Invalid Cohere result")
    for key in ("texts", "raw"):
        texts = result.get(key)
        if (
            not isinstance(texts, list)
            or len(texts) != count
            or not all(isinstance(t, str) for t in texts)
        ):
            raise ValueError(f"Invalid Cohere {key} count or type")
    unresolved = result.get("unresolved")
    if not isinstance(unresolved, list) or any(
        type(i) is not int or not 1 <= i <= count for i in unresolved
    ):
        raise ValueError("Invalid unresolved chunk indices")
    audit = result.get("recovery")
    if not isinstance(audit, list) or not isinstance(result.get("stats"), dict):
        raise ValueError("Invalid Cohere diagnostics")
    for entry in audit:
        if (
            not isinstance(entry, dict)
            or type(entry.get("chunk")) is not int
            or not 1 <= entry["chunk"] <= count
        ):
            raise ValueError("Invalid Cohere retry index")
        for key in ("warnings", "reject"):
            reasons = entry.get(key)
            if not isinstance(reasons, list) or not all(isinstance(x, str) for x in reasons):
                raise ValueError("Invalid Cohere recovery reasons")
