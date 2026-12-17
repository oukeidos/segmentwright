"""Sample-exact validation shared with the isolated worker (stdlib only)."""

MAX_SAMPLES = 472_000
SAMPLE_RATE = 16_000


def validate_bounds(bounds: list, total_samples: int) -> None:
    if not bounds or total_samples <= 0:
        raise ValueError("Haas requires nonempty audio and a complete chunk plan")
    cursor = 0
    for pair in bounds:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Invalid Haas sample bounds")
        start, end = pair
        if type(start) is not int or type(end) is not int:
            raise ValueError("Haas bounds must be integer sample indices")
        if start != cursor or not 0 < end - start <= MAX_SAMPLES or end > total_samples:
            raise ValueError("Haas chunks must cover audio contiguously and stay <=29.5 seconds")
        cursor = end
    if cursor != total_samples:
        raise ValueError("Haas plan does not cover the entire source")
