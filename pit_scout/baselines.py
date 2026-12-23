from dataclasses import dataclass, replace
from typing import Literal


# Grid cells use (x, y). A future stack can use (x, y, level).
Location = tuple[int, int] | tuple[int, int, int] | str


@dataclass(frozen=True)
class Belief:
    kind: str
    status: Literal["observed", "estimated", "uncertain"]


class Memories:
    """One agent's location map. Missing entries mean unknown, never empty."""

    def __init__(self, *, persistent=True):
        self.persistent = persistent
        self._cells: dict[Location, Belief] = {}

    def recall(self, location: Location) -> Belief | None:
        return self._cells.get(location)

    def locate(self, kind: str, *, include_uncertain=False) -> tuple[Location, ...]:
        """Return all candidate locations without inventing individual block IDs."""
        return tuple(place for place, belief in self._cells.items()
                     if belief.kind == kind and
                     (include_uncertain or belief.status != "uncertain"))

    def invalidate(self, location: Location):
        belief = self.recall(location)
        if belief is not None:
            self._cells[location] = replace(belief, status="uncertain")

    def update(self, public):
        """Merge detections. Occluded cells retain their previous beliefs."""
        for kind, place in public["seen"]:
            if kind == "target":
                # There is exactly one target in this version of the world.
                for previous in self.locate(kind, include_uncertain=True):
                    del self._cells[previous]
            self._cells[place] = Belief(kind, "observed")

    def moved(self, source: Location, destination: Location):
        """Use the commanded motion, never the evaluator's placement result."""
        block = self.recall(source)
        for place in (source, destination):
            self.invalidate(place)
            if isinstance(place, tuple):
                for other in self._cells:
                    if isinstance(other, tuple) and max(
                        abs(place[0]-other[0]), abs(place[1]-other[1])
                    ) <= 1:
                        self.invalidate(other)
        if block is not None:
            self._cells[destination] = Belief(block.kind, "estimated")

    def next_task(self):
        if not self.persistent:
            self.reset()

    def reset(self):
        self._cells.clear()


def strategies():
    """Map unique names to factories taking a seed and returning obs -> action."""
    raise NotImplementedError('TODO-05')
