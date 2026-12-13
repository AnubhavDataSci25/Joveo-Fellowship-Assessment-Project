"""Per-thread external-work limits and structured events."""

import json
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal

from src.config import Settings

LOGGER = logging.getLogger("talent_scout.events")
CallKind = Literal["model", "http"]


@contextmanager
def event_logging(enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    old_level, old_propagation = LOGGER.level, LOGGER.propagate
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    LOGGER.addHandler(handler)
    try:
        yield
    finally:
        LOGGER.removeHandler(handler)
        LOGGER.setLevel(old_level)
        LOGGER.propagate = old_propagation


class RunBudget:
    def __init__(
        self,
        settings: Settings,
        saved: dict,
        run_id: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings
        self.run_id = run_id
        self.clock = clock
        self.sleep = sleep
        self.active = float(saved.get("active_seconds", 0))
        self.counts = {
            "model": int(saved.get("model_calls", 0)),
            "http": int(saved.get("http_calls", 0)),
        }
        self.used = list(saved.get("models_used", []))
        self.disabled = list(saved.get("unavailable_providers", []))
        self.rate_limited = bool(saved.get("model_rate_limited", False))
        self.preferred = saved.get("preferred_provider")

    @property
    def remaining(self) -> float:
        return max(0, self.settings.max_run_seconds - self.active)

    def available(self, kind: CallKind, *, after: float = 0) -> bool:
        limit = (
            self.settings.max_run_model_calls
            if kind == "model"
            else self.settings.max_run_http_calls
        )
        minimum = (
            min(self.settings.http_timeout_seconds, self.settings.max_run_seconds)
            if kind == "model"
            else 0
        )
        remaining = self.remaining - after
        return self.counts[kind] < limit and remaining > 0 and remaining >= minimum

    def reserve(self, kind: CallKind) -> bool:
        if not self.available(kind):
            return False
        self.counts[kind] += 1
        return True

    def wait(
        self, seconds: float, *, sleep: Callable[[float], None] | None = None
    ) -> bool:
        if seconds >= self.remaining:
            return False
        started = self.clock()
        (sleep or self.sleep)(seconds)
        self.active += max(seconds, self.clock() - started)
        return True

    def record(
        self,
        started: float,
        *,
        stage: str,
        provider: str,
        attempt: int,
        outcome: str,
        model: str | None = None,
        rows: int | None = None,
    ) -> None:
        duration = max(0.0, self.clock() - started)
        self.active += duration
        LOGGER.info(
            "%s",
            json.dumps(
                {
                    "run_id": self.run_id,
                    "stage": stage,
                    "provider": provider,
                    "model": model,
                    "attempt": attempt,
                    "duration_ms": round(duration * 1000),
                    "outcome": outcome,
                    "model_calls": self.counts["model"],
                    "http_calls": self.counts["http"],
                    "rows": rows,
                },
                separators=(",", ":"),
            ),
        )

    def snapshot(self) -> dict:
        return {
            "active_seconds": self.active,
            "model_calls": self.counts["model"],
            "http_calls": self.counts["http"],
            "models_used": self.used,
            "unavailable_providers": self.disabled,
            "model_rate_limited": self.rate_limited,
            "preferred_provider": self.preferred,
        }
