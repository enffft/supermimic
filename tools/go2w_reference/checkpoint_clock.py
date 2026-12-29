"""Monotonic wall-time checkpoints, decided at complete training iterations."""

import math
from time import monotonic


class CheckpointClock:
    def __init__(self, seconds, interval, *, elapsed_before=0., next_index=1, now=monotonic):
        if (not all(math.isfinite(x) for x in (seconds, interval, elapsed_before))
                or not 0 < interval <= seconds or not 0 <= elapsed_before < seconds or next_index < 1):
            raise ValueError("Invalid checkpoint time budget or exhausted resumed run")
        self.seconds, self.interval = seconds, interval
        self.elapsed_before = elapsed_before
        self.next_index, self.now = next_index, now
        self.started = now()

    def due(self):
        elapsed = self.elapsed_before + (self.now() - self.started)
        index = self.next_index
        schedule = []
        # If one iteration spanned several deadlines, save the completed state
        # once and explicitly list every deadline it covers.
        while index * self.interval < self.seconds and index * self.interval <= elapsed:
            schedule.append(index * self.interval)
            index += 1
        final = elapsed >= self.seconds
        if final:
            schedule.append(self.seconds)
        if not schedule:
            return None
        self.next_index = index
        return {"elapsed_seconds": elapsed, "scheduled_seconds": schedule, "next_index": index,
                "final": final, "save_interval_seconds": self.interval, "budget_seconds": self.seconds}
