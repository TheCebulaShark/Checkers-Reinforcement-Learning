from __future__ import annotations

from typing import List

from .game import CheckersGame
from .move import Move
from .pieces import PieceType, PlayerColor


class TextUI:
    def __init__(self, game: CheckersGame) -> None:
        self.game = game

    def render(self) -> None:
        size = self.game.size
        header = "   " + " ".join(f"{c:2d}" for c in range(size))
        print(header)
        for r in range(size):
            row_cells: List[str] = []
            for c in range(size):
                cell = self.game.board.get((r, c))
                if cell is None:
                    row_cells.append(" .")
                else:
                    symbol = "W" if cell.color is PlayerColor.WHITE else "B"
                    if cell.kind is PieceType.MAN:
                        symbol = symbol.lower()
                    row_cells.append(f" {symbol}")
            print(f"{r:2d} " + "".join(row_cells))
        print("")

    def format_move(self, move: Move) -> str:
        separator = "x" if move.is_capture else "-"
        coords = [f"({r},{c})" for (r, c) in move.path]
        return separator.join(coords)

    def prompt_move(self) -> Move:
        legal = self.game.get_legal_moves()
        if not legal:
            raise RuntimeError("No legal moves.")
        print("Legal moves:")
        for idx, mv in enumerate(legal):
            extra = f" captures={mv.capture_count}" if mv.is_capture else ""
            print(f"  [{idx}] {self.format_move(mv)}{extra}")
        while True:
            raw = input("Choose move by index: ").strip()
            if not raw:
                continue
            try:
                choice = int(raw)
                if 0 <= choice < len(legal):
                    return legal[choice]
            except ValueError:
                pass
            print("Invalid choice, try again.")
