from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

from .pieces import Piece, PieceType, PlayerColor
from .move import Move, Coordinate


def _playable_square(row: int, col: int) -> bool:
    return (row + col) % 2 == 1


@dataclass
class Board:
    size: int = 10
    grid: List[List[Optional[Piece]]] = None

    def __post_init__(self) -> None:
        if self.size < 4 or self.size % 2 != 0:
            raise ValueError("Board size must be even and at least 4.")
        
        if self.grid is None:
            self.grid = [[None for _ in range(self.size)] for _ in range(self.size)]

    @classmethod
    def initial(cls, size: int = 10) -> "Board":
        board = cls(size=size)
        rows_to_fill = size // 2 - 1

        for row in range(rows_to_fill):
            for col in range(size):
                if _playable_square(row, col):
                    board.grid[row][col] = Piece(color=PlayerColor.BLACK)

        for row in range(size - rows_to_fill, size):
            for col in range(size):
                if _playable_square(row, col):
                    board.grid[row][col] = Piece(color=PlayerColor.WHITE)

        return board

    @classmethod
    def from_tuple(cls, board_tuple: tuple, size: int) -> "Board":
        """Creates a Board instance from a hashable tuple representation."""
        board = cls(size=size)
        grid: List[List[Optional[Piece]]] = []
        for r, row_tuple in enumerate(board_tuple):
            row: List[Optional[Piece]] = []
            for c, cell_tuple in enumerate(row_tuple):
                if cell_tuple:
                    color = PlayerColor[cell_tuple[0]]
                    kind = PieceType[cell_tuple[1]]
                    row.append(Piece(color=color, kind=kind))
                else:
                    row.append(None)
            grid.append(row)
        board.grid = grid
        return board

    def clone(self) -> "Board":
        new_grid: List[List[Optional[Piece]]] = [
            [cell if cell is None else replace(cell) for cell in row] for row in self.grid
        ]

        return Board(size=self.size, grid=new_grid)

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.size and 0 <= col < self.size

    def get(self, pos: Coordinate) -> Optional[Piece]:
        r, c = pos
        return self.grid[r][c] if self.in_bounds(r, c) else None

    def set(self, pos: Coordinate, piece: Optional[Piece]) -> None:
        r, c = pos

        if not self.in_bounds(r, c):
            raise IndexError("Position out of bounds.")
        
        self.grid[r][c] = piece

    def remove(self, pos: Coordinate) -> None:
        self.set(pos, None)

    def move_piece(self, move: Move) -> None:
        piece = self.get(move.start)

        if piece is None:
            raise ValueError("No piece at move start.")
        
        self.remove(move.start)

        for cap in move.captured:
            self.remove(cap)

        end_row, _ = move.end

        if not piece.is_king:
            promote_row = 0 if piece.color is PlayerColor.WHITE else self.size - 1
            if end_row == promote_row:
                piece = Piece(color=piece.color, kind=PieceType.KING)

        self.set(move.end, piece)

    def to_matrix(self) -> List[List[Optional[Piece]]]:
        return [row.copy() for row in self.grid]

    def serialize(self) -> List[List[Optional[Tuple[str, str]]]]:
        """Lightweight state representation (color, type)."""
        serialized: List[List[Optional[Tuple[str, str]]]] = []

        for row in self.grid:
            serialized_row: List[Optional[Tuple[str, str]]] = []

            for cell in row:
                if cell is None:
                    serialized_row.append(None)
                else:
                    serialized_row.append((cell.color.name, cell.kind.name))

            serialized.append(serialized_row)
            
        return serialized

    def serialize_to_tuple(self) -> tuple:
        """Lightweight, hashable state representation."""
        return tuple(
            tuple(
                (cell.color.name, cell.kind.name) if cell is not None else None
                for cell in row
            )
            for row in self.grid
        )
