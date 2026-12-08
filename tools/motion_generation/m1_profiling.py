"""Low-overhead opt-in function timing for offline M1 generation.

The wrappers do a single context lookup when profiling is disabled. During a
profile run they collect inclusive and exclusive time, so nested modules can
be compared without double counting.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import time


_ACTIVE = ContextVar("m1_profile_collector", default=None)


class ProfileCollector:
    def __init__(self):
        self.calls = defaultdict(int)
        self.inclusive_s = defaultdict(float)
        self.exclusive_s = defaultdict(float)
        self._stack = []

    def as_dict(self):
        names = sorted(set(self.calls) | set(self.inclusive_s))
        total = sum(self.exclusive_s.values())
        return {
            name: {
                "calls": int(self.calls[name]),
                "inclusive_s": float(self.inclusive_s[name]),
                "exclusive_s": float(self.exclusive_s[name]),
                "exclusive_percent": float(100.0 * self.exclusive_s[name] / total) if total else 0.0,
            }
            for name in names
        }


@contextmanager
def profile_mode(collector: ProfileCollector | None = None):
    collector = ProfileCollector() if collector is None else collector
    token = _ACTIVE.set(collector)
    try:
        yield collector
    finally:
        _ACTIVE.reset(token)


def profiled(name: str):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            collector = _ACTIVE.get()
            if collector is None:
                return function(*args, **kwargs)
            started = time.perf_counter()
            frame = [str(name), started, 0.0]
            collector._stack.append(frame)
            try:
                return function(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                collector._stack.pop()
                collector.calls[name] += 1
                collector.inclusive_s[name] += elapsed
                collector.exclusive_s[name] += max(0.0, elapsed - frame[2])
                if collector._stack:
                    collector._stack[-1][2] += elapsed
        return wrapped
    return decorate


__all__ = ["ProfileCollector", "profile_mode", "profiled"]
