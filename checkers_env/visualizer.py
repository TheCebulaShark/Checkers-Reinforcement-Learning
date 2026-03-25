import os
import glob
import imageio
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Dict

from .game import CheckersGame, PlayerColor
from .pieces import PieceType

def visualize_board(game: CheckersGame, ax: plt.Axes = None):
    """
    Renders current board state using matplotlib.

    Args:
        game (CheckersGame): Game instance to visualize.
        ax (plt.Axes, optional): Matplotlib axes, where game is drawn.
                                 If None, creates new fig and axes.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        ax.clear()

    board_size = game.size

    for r in range(board_size):
        for c in range(board_size):
            color = "#F0D9B5" if (r + c) % 2 == 0 else "#B58863"
            rect = patches.Rectangle((c, r), 1, 1, facecolor=color)
            ax.add_patch(rect)

    for r in range(board_size):
        for c in range(board_size):
            piece = game.board.get((r, c))
            if piece:
                piece_color = 'white' if piece.color == PlayerColor.WHITE else '#402E1D'
                edge_color = 'black' if piece.color == PlayerColor.WHITE else 'black'

                circle = patches.Circle((c + 0.5, r + 0.5), 0.4, facecolor=piece_color,
                                        edgecolor=edge_color, linewidth=2)
                ax.add_patch(circle)

                if piece.is_king:
                    king_color = 'black' if piece.color == PlayerColor.WHITE else 'gold'
                    ax.text(c + 0.5, r + 0.5, '★',
                            ha='center', va='center', fontsize=20, color=king_color,
                            fontweight='bold')

    ax.set_xlim(0, board_size)
    ax.set_ylim(0, board_size)
    ax.set_aspect('equal', adjustable='box')
    ax.invert_yaxis()

    ax.set_xticks([i + 0.5 for i in range(board_size)], labels=range(board_size))
    ax.set_yticks([i + 0.5 for i in range(board_size)], labels=range(board_size))
    ax.tick_params(axis='both', which='both', length=0)

    title = f"Gracz: {game.current_player.name}"
    ax.set_title(title, fontsize=14, fontweight='bold')

def create_game_gif(
    agents: Dict[PlayerColor, 'PolicyIterationAgent'],
    board_size: int,
    gif_filename: str = "checkers_game.gif",
    max_moves: int = 100,
    frame_duration: float = 1.0,
    end_frame_duration: float = 5.0,
):
    """
    Simulates a game between two agents and creates a looping animated GIF of the match.

    Args:
        agents (Dict[PlayerColor, 'PolicyIterationAgent']): Dict mapping player colors to agent instances.
        board_size (int): The size of the game board.
        gif_filename (str): The filename for the output GIF.
        max_moves (int): The maximum number of moves before the game is considered a draw.
        frame_duration (float): The duration of each frame in seconds.
        end_frame_duration (float): The duration of the final frame in seconds.
    """
    frames_dir = "gif_frames"
    if os.path.exists(frames_dir):
        for f in glob.glob(os.path.join(frames_dir, "*.png")):
            os.remove(f)
    else:
        os.makedirs(frames_dir)

    frame_files = []

    game = CheckersGame(size=board_size)
    fig, ax = plt.subplots(figsize=(6, 6))
    print("Rozpoczynanie demonstracji i tworzenie klatek GIF-a...")

    for move_count in range(max_moves + 1):
        visualize_board(game, ax=ax)
        
        is_last_frame = game.is_game_over() or move_count == max_moves
        if is_last_frame:
            winner = game.winner()
            if winner:
                ax.set_title(f"Koniec gry! Wygrywa: {winner.name}", fontsize=16, color='green')
            else:
                ax.set_title(f"Koniec gry! (Limit lub remis)", fontsize=16, color='orange')

        frame_path = os.path.join(frames_dir, f"frame_{move_count:03d}.png")
        plt.savefig(frame_path)
        frame_files.append(frame_path)

        if is_last_frame:
            break
            
        current_player = game.current_player
        state_repr = game.get_current_state_representation()
        legal_moves = game.get_legal_moves()
        if not legal_moves: break
        chosen_move = agents[current_player].get_action(state_repr, legal_moves)
        game.apply_move(chosen_move)

    plt.close(fig)

    print(f"Tworzenie pliku GIF: {gif_filename}...")
    durations = [frame_duration] * (len(frame_files) - 1) + [end_frame_duration]
    with imageio.get_writer(gif_filename, mode='I', duration=durations, loop=0) as writer:
        for filename in frame_files:
            writer.append_data(imageio.imread(filename))

    print("Czyszczenie plików tymczasowych...")
    for filename in frame_files: os.remove(filename)
    os.rmdir(frames_dir)
    print(f"GIF '{gif_filename}' został pomyślnie utworzony.")