"""A Scribe run can hand off audio and the original v1 document without reading them back."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..vad import VadResult


@dataclass(frozen=True)
class ScribeResult:
    payload: dict[str, Any]
    audio: Path
    duration_sec: float
    vad: VadResult | None
    calls: tuple[dict[str, Any], ...] = ()

    def usage_report(self) -> dict[str, Any]:
        metadata = self.payload["metadata"]
        return {
            "schema": "segmentwright.token_usage_report.v1",
            "transcription_backend": metadata["backend"],
            "model": metadata.get("model") or metadata.get("models"),
            "preset": metadata.get("preset"),
            "call_count": len(self.calls),
            "api_call_count": sum(
                (c.get("http") or {}).get("attempts", 1) for c in self.calls if not c["cache_hit"]
            ),
            "cache_hit_count": sum(c["cache_hit"] for c in self.calls)
            if self.calls
            else int(metadata.get("cache_hit", False)),
            "calls": list(self.calls),
        }
