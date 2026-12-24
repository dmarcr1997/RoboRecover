"""Evaluation conditions for a single frozen policy."""
from dataclasses import dataclass
from .memory import Belief, Memories  # Preserve the original import path.


@dataclass(frozen=True)
class Condition:
    persistent: bool
    curious: bool


GROUPS = {
    "A": Condition(False, False),
    "B": Condition(True, False),
    "C": Condition(False, True),
    "D": Condition(True, True),
}


def explore(public, beliefs, rng):
    """TODO-05. Return an off-objective action index or None to keep the policy action."""
    raise NotImplementedError("TODO-05")
