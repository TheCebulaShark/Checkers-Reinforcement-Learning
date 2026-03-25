from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

Coordinate = Tuple[int, int]


@dataclass(frozen=True)
class Move:
    path: Tuple[Coordinate, ...]
    captured: Tuple[Coordinate, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if len(self.path) < 1:
            raise ValueError("Move must include at least a start square.")

    @property
    def start(self) -> Coordinate:
        return self.path[0]

    @property
    def end(self) -> Coordinate:
        return self.path[-1]

    @property
    def is_capture(self) -> bool:
        return len(self.captured) > 0

    @property
    def capture_count(self) -> int:
        return len(self.captured)

    def extend(self, next_pos: Coordinate, captured: Coordinate) -> "Move":
        new_path: List[Coordinate] = list(self.path)
        new_path.append(next_pos)
        new_captured: List[Coordinate] = list(self.captured)
        new_captured.append(captured)
        return Move(path=tuple(new_path), captured=tuple(new_captured))


class EndTurnMove(Move):
    """A special move object to signify the end of a turn during a chain capture."""
    def __init__(self):
        object.__setattr__(self, 'path', tuple())
        object.__setattr__(self, 'captured', tuple())

    def __repr__(self) -> str:
        return "EndTurnMove()"

    def __eq__(self, other):
        return isinstance(other, EndTurnMove)

    def __hash__(self):
        return hash("EndTurnMove")
