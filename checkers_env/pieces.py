from __future__ import annotations

from enum import Enum, auto
from dataclasses import dataclass


class PlayerColor(Enum):
    WHITE = auto()
    BLACK = auto()

    def opponent(self) -> "PlayerColor":
        return PlayerColor.BLACK if self is PlayerColor.WHITE else PlayerColor.WHITE

    @property
    def forward_step(self) -> int:
        # White moves "up" (towards lower row indices), black moves "down".
        return -1 if self is PlayerColor.WHITE else 1


class PieceType(Enum):
    MAN = auto()
    KING = auto()


@dataclass(frozen=True)
class Piece:
    color: PlayerColor
    kind: PieceType = PieceType.MAN

    @property
    def is_king(self) -> bool:
        return self.kind is PieceType.KING
