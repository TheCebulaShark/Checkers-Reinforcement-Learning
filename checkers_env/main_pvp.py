from __future__ import annotations

import argparse

from .game import CheckersGame
from .ui_text import TextUI


def run_cli(board_size: int) -> None:
    game = CheckersGame(size=board_size)
    ui = TextUI(game)

    print(f"Starting checkers on {board_size}x{board_size}. White moves first.")
    while True:
        ui.render()
        if game.is_game_over():
            winner = game.winner()
            print(f"Game over. Winner: {winner.name if winner else 'none'}")
            break
        print(f"Current player: {game.current_player.name}")
        move = ui.prompt_move()
        result = game.apply_move(move)
        if result.penalty:
            print(result.message)
            continue
        if not result.valid:
            print(result.message)
            continue
        if result.became_king:
            print("Promotion to king!")
        if result.capture_count:
            print(f"Captured {result.capture_count} piece(s).")


def main() -> None:
    # Unused Terminal UI based PvP to check enviroment
    parser = argparse.ArgumentParser(description="Two-player checkers (text UI).")
    parser.add_argument("--size", type=int, default=10, help="Board size (even, >=6). Default 10.")
    args = parser.parse_args()
    run_cli(args.size)


if __name__ == "__main__":
    main()

