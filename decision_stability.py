"""Causal display-only persistence for instantaneous combined decisions."""

from collections import deque


class DecisionStability:
    """Require consecutive usable evidence; never hold a contrary verdict onscreen."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._samples = deque()
        self._candidate = None
        self._last_stable = None
        self._last_timestamp = None
        self._context = None

    def update(self, accepted, timestamp_ms, *, valid=True, context=None):
        if self._context != context:
            self.reset()
            self._context = context
        if self._last_timestamp is not None and (
                timestamp_ms <= self._last_timestamp or timestamp_ms - self._last_timestamp > 500):
            self.reset()
            self._context = context
        self._last_timestamp = timestamp_ms
        if not valid or type(accepted) is not bool:
            self.reset()
            self._context = context
            return self._result("unavailable", None, None, 0, 0, 250, "unusable_frame")
        if accepted != self._candidate:
            self._samples.clear()
            self._candidate = accepted
        self._samples.append(timestamp_ms)
        while self._samples and timestamp_ms - self._samples[0] > 1500:
            self._samples.popleft()
        required = 300 if self._last_stable is not None and accepted != self._last_stable else 250
        elapsed = timestamp_ms - self._samples[0]
        stable = len(self._samples) >= 3 and elapsed >= required
        if stable:
            self._last_stable = accepted
        return self._result("stable" if stable else "pending", accepted if stable else None,
                            accepted, len(self._samples), elapsed, required,
                            "confirmed" if stable else "hold_steady")

    @staticmethod
    def _result(state, accepted, instantaneous, count, elapsed, required, reason):
        return {"state": state, "accepted": accepted, "instantaneous_accepted": instantaneous,
                "sample_count": count, "elapsed_ms": elapsed, "required_ms": required,
                "reason": reason, "method": "consecutive_dwell", "warmup_ms": 250,
                "switch_ms": 300, "max_gap_ms": 500, "max_window_ms": 1500, "min_samples": 3}
