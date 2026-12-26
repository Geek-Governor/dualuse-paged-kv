"""Pure-stdlib stateful property fuzzer and ddmin counterexample shrinker.

Provides `ActionStep`, `StatefulRuleSystem`, `ddmin_shrink_trace`, and
`run_stateful_fuzzer` for self-contained multi-step invariant testing.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclasses.dataclass(frozen=True)
class ActionStep:
    """Serializable single step in a stateful test trace."""

    name: str
    kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "kwargs": dict(self.kwargs)}


class StatefulRuleSystem:
    """Interface for multi-step stateful rule-based property testing."""

    def reset(self) -> None:
        raise NotImplementedError

    def available_actions(self, rng: random.Random) -> List[ActionStep]:
        raise NotImplementedError

    def apply(self, step: ActionStep) -> None:
        raise NotImplementedError

    def check_invariants(self) -> Optional[str]:
        """Return None if all invariants hold, or a failure reason string."""
        raise NotImplementedError


def _trace_sha256(trace: Sequence[ActionStep]) -> str:
    blob = json.dumps([s.to_dict() for s in trace], sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _replay_trace(system: StatefulRuleSystem, trace: Sequence[ActionStep]) -> Tuple[bool, Optional[str], int]:
    """Replay a trace and return (passed, failure_reason, failing_step_idx)."""
    system.reset()
    for idx, step in enumerate(trace):
        try:
            system.apply(step)
        except Exception as ex:
            return False, f"exception@{step.name}: {type(ex).__name__}: {ex}", idx
        try:
            viol = system.check_invariants()
        except Exception as ex:
            return False, f"invariant_exception@{step.name}: {type(ex).__name__}: {ex}", idx
        if viol is not None:
            return False, str(viol), idx
    return True, None, -1


def ddmin_shrink_trace(
    system: StatefulRuleSystem,
    failing_trace: Sequence[ActionStep],
    *,
    max_rounds: int = 80,
) -> Tuple[List[ActionStep], str]:
    """Delta-debugging shrinker returning a minimal reproducible failing trace."""
    current = list(failing_trace)
    ok, last_reason, fail_idx = _replay_trace(system, current)
    if ok:
        return current, ""
    if fail_idx >= 0 and fail_idx + 1 < len(current):
        current = current[: fail_idx + 1]

    rounds = 0
    granularity = 2
    while len(current) > 1 and rounds < max_rounds:
        reduced = False
        chunk_len = max(1, (len(current) + granularity - 1) // granularity)
        i = 0
        while i < len(current) and rounds < max_rounds:
            cand = current[:i] + current[i + chunk_len :]
            if cand:
                rounds += 1
                ok_c, reason_c, fidx_c = _replay_trace(system, cand)
                if not ok_c:
                    current = cand[: fidx_c + 1] if (0 <= fidx_c < len(cand)) else cand
                    last_reason = reason_c or last_reason
                    granularity = max(2, granularity - 1)
                    reduced = True
                    break
            i += chunk_len
        if not reduced:
            if granularity >= len(current):
                break
            granularity = min(len(current), granularity * 2)

    return current, str(last_reason or "unknown_violation")


def run_stateful_fuzzer(
    system: StatefulRuleSystem,
    *,
    num_traces: int = 100,
    max_steps: int = 40,
    seed: int = 2026,
    shrink: bool = True,
    max_shrink_rounds: int = 80,
) -> Dict[str, Any]:
    """Run multi-trace stateful fuzzing with optional ddmin shrinking on failure."""
    t0 = time.monotonic()
    rng = random.Random(int(seed))
    total_transitions = 0
    traces_completed = 0
    action_counts: Dict[str, int] = {}

    for t_idx in range(int(num_traces)):
        system.reset()
        trace: List[ActionStep] = []
        for _s_idx in range(int(max_steps)):
            acts = system.available_actions(rng)
            if not acts:
                break
            step = rng.choice(acts)
            trace.append(step)
            action_counts[step.name] = action_counts.get(step.name, 0) + 1
            total_transitions += 1

            failure_reason: Optional[str] = None
            try:
                system.apply(step)
            except Exception as ex:
                failure_reason = f"exception@{step.name}: {type(ex).__name__}: {ex}"

            if failure_reason is None:
                try:
                    failure_reason = system.check_invariants()
                except Exception as ex:
                    failure_reason = f"invariant_exception@{step.name}: {type(ex).__name__}: {ex}"

            if failure_reason is not None:
                raw_len = len(trace)
                shrunk_trace = list(trace)
                shrunk_reason = failure_reason
                if shrink:
                    shrunk_trace, shrunk_reason = ddmin_shrink_trace(
                        system, trace, max_rounds=max_shrink_rounds
                    )
                return {
                    "ok": False,
                    "seed": int(seed),
                    "traces_run": t_idx + 1,
                    "total_transitions": total_transitions,
                    "failing_trace_index": t_idx,
                    "raw_trace_len": raw_len,
                    "shrunk_trace_len": len(shrunk_trace),
                    "failure_reason": shrunk_reason,
                    "raw_failure_reason": failure_reason,
                    "counterexample_sha256": _trace_sha256(shrunk_trace),
                    "shrunk_trace": [s.to_dict() for s in shrunk_trace],
                    "action_counts": action_counts,
                    "wall_s": round(time.monotonic() - t0, 3),
                }
        traces_completed += 1

    return {
        "ok": True,
        "seed": int(seed),
        "traces_run": traces_completed,
        "total_transitions": total_transitions,
        "action_counts": action_counts,
        "wall_s": round(time.monotonic() - t0, 3),
    }
