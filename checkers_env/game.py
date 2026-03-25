from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .board import Board, _playable_square
from .move import Move, Coordinate, EndTurnMove
from .pieces import Piece, PieceType, PlayerColor


@dataclass
class MoveResult:
    move: Optional[Move]
    valid: bool
    penalty: bool = False
    message: str = ""
    capture_count: int = 0
    became_king: bool = False
    next_player: PlayerColor = PlayerColor.WHITE
    penalty_lost_pieces: int = 0
    penalty_lost_kings: int = 0


Diagonal = Tuple[int, int]


class CheckersGame:
    def __init__(self, size: int = 10) -> None:
        self.board = Board.initial(size=size)
        self.current_player = PlayerColor.WHITE
        self.history: List[Move] = []
        self.active_chain_capture_pos: Optional[Coordinate] = None

    @property
    def size(self) -> int:
        return self.board.size

    def clone(self) -> "CheckersGame":
        new_game = CheckersGame(size=self.size)
        new_game.board = self.board.clone()
        new_game.current_player = self.current_player
        new_game.history = self.history[:]
        new_game.active_chain_capture_pos = self.active_chain_capture_pos
        return new_game

    @classmethod
    def from_representation(cls, state_repr: tuple, size: int) -> "CheckersGame":
        """Creates a CheckersGame instance from a hashable state representation."""
        if len(state_repr) == 2:
            board_tuple, player = state_repr
            chain_pos = None
        else:
            board_tuple, player, chain_pos = state_repr

        game = cls(size=size)
        game.board = Board.from_tuple(board_tuple, size)
        game.current_player = player
        game.active_chain_capture_pos = chain_pos
        return game

    def reset(self, size: Optional[int] = None) -> None:
        self.board = Board.initial(size=size or self.size)
        self.current_player = PlayerColor.WHITE
        self.active_chain_capture_pos = None
        self.history.clear()

    def _diagonals(self) -> List[Diagonal]:
        return [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    def _piece_belongs_to_current(self, pos: Coordinate) -> bool:
        piece = self.board.get(pos)
        return piece is not None and piece.color is self.current_player

    def _simple_moves_for_man(self, pos: Coordinate, piece: Piece) -> List[Move]:
        moves: List[Move] = []
        dr = piece.color.forward_step
        for dc in (-1, 1):
            nr, nc = pos[0] + dr, pos[1] + dc
            if self.board.in_bounds(nr, nc) and _playable_square(nr, nc) and self.board.get((nr, nc)) is None:
                moves.append(Move(path=((pos[0], pos[1]), (nr, nc))))
        return moves

    def _simple_moves_for_king(self, pos: Coordinate) -> List[Move]:
        moves: List[Move] = []
        for dr, dc in self._diagonals():
            nr, nc = pos[0] + dr, pos[1] + dc
            while self.board.in_bounds(nr, nc) and self.board.get((nr, nc)) is None:
                moves.append(Move(path=((pos[0], pos[1]), (nr, nc))))
                nr += dr
                nc += dc
        return moves

    def _man_captures(self, pos: Coordinate, piece: Piece) -> List[Move]:
        """Finds all possible single-jump captures for a man."""
        captures: List[Move] = []
        for dr, dc in self._diagonals():
            mid = (pos[0] + dr, pos[1] + dc)
            land = (pos[0] + 2 * dr, pos[1] + 2 * dc)

            if not (self.board.in_bounds(*land) and self.board.in_bounds(*mid)):
                continue

            target = self.board.get(mid)
            if target is None or target.color is piece.color:
                continue

            if self.board.get(land) is not None or not _playable_square(*land):
                continue

            captures.append(Move(path=(pos, land), captured=(mid,)))
        return captures

    def _king_captures(self, pos: Coordinate, piece: Piece) -> List[Move]:
        """Finds all possible single-jump captures for a king."""
        captures: List[Move] = []
        for dr, dc in self._diagonals():
            # Fly along the diagonal to find a piece to capture
            fly_r, fly_c = pos[0] + dr, pos[1] + dc
            while self.board.in_bounds(fly_r, fly_c) and self.board.get((fly_r, fly_c)) is None:
                fly_r += dr
                fly_c += dc

            # If we went off board or didn't find a piece, this diagonal is invalid for capture
            if not self.board.in_bounds(fly_r, fly_c):
                continue

            target_pos = (fly_r, fly_c)
            target = self.board.get(target_pos)
            if target is None or target.color is piece.color:
                continue

            # Find landing spots behind a piece to capture.
            landing_r, landing_c = target_pos[0] + dr, target_pos[1] + dc
            while self.board.in_bounds(landing_r, landing_c) and self.board.get((landing_r, landing_c)) is None:
                # Found a valid landing spot
                captures.append(Move(path=(pos, (landing_r, landing_c)), captured=(target_pos,)))
                landing_r += dr
                landing_c += dc
        return captures

    def _capture_moves_for_piece(self, pos: Coordinate, piece: Piece) -> List[Move]:
        if piece.is_king:
            return self._king_captures(pos, piece)
        return self._man_captures(pos, piece)

    def _simple_moves_for_piece(self, pos: Coordinate, piece: Piece) -> List[Move]:
        return self._simple_moves_for_king(pos) if piece.is_king else self._simple_moves_for_man(pos, piece)

    def _get_all_player_moves(self, player: PlayerColor) -> Tuple[List[Move], List[Move]]:
        """Helper to get all capture and simple moves for a player."""
        captures: List[Move] = []
        non_captures: List[Move] = []
        for r in range(self.size):
            for c in range(self.size):
                piece = self.board.get((r, c))
                if piece is None or piece.color is not player:
                    continue
                captures.extend(self._capture_moves_for_piece((r, c), piece))
                non_captures.extend(self._simple_moves_for_piece((r, c), piece))
        return captures, non_captures

    def get_legal_moves(self, player: Optional[PlayerColor] = None) -> List[Move]:
        player = player or self.current_player

        # If in a chain capture, only allow follow-up captures or ending the turn.
        if self.active_chain_capture_pos:
            piece = self.board.get(self.active_chain_capture_pos)
            if piece and piece.color is player:
                follow_up_captures = self._capture_moves_for_piece(self.active_chain_capture_pos, piece)
                # The player can choose to continue capturing or end their turn (with possible penalty if they skip captures).
                return follow_up_captures + [EndTurnMove()]
            else:
                self.active_chain_capture_pos = None

        captures, non_captures = self._get_all_player_moves(player)
        
        return captures + non_captures

    def apply_move(self, move: Move) -> MoveResult:
        # --- Case 1: Player chooses to end a chain capture turn ---
        if isinstance(move, EndTurnMove):
            if not self.active_chain_capture_pos:
                return MoveResult(move=None, valid=False, message="Cannot end turn when not in a chain capture.")

            piece = self.board.get(self.active_chain_capture_pos)
            follow_up_captures = self._capture_moves_for_piece(self.active_chain_capture_pos, piece) if piece else []
            penalty_applied = False
            lost_pieces = 0
            lost_kings = 0

            # If there were still captures available, ending the turn forfeits that piece.
            if follow_up_captures and piece:
                lost_pieces = 1
                lost_kings = 1 if piece.is_king else 0
                self.board.remove(self.active_chain_capture_pos)
                penalty_applied = True

            self.active_chain_capture_pos = None
            self.current_player = self.current_player.opponent()
            return MoveResult(
                move=move,
                valid=True,
                penalty=penalty_applied,
                penalty_lost_pieces=lost_pieces,
                penalty_lost_kings=lost_kings,
                message="Chain capture turn ended." if not penalty_applied else "Piece forfeited for skipping further capture.",
                next_player=self.current_player,
            )

        # --- Case 2: Regular move (simple or capture) ---
        if self.active_chain_capture_pos:
            # Only allow captures from the active piece, or EndTurnMove (handled above).
            piece = self.board.get(self.active_chain_capture_pos)
            if piece is None or move.start != self.active_chain_capture_pos:
                return MoveResult(move=None, valid=False, message="Must continue capture with the same piece.")
            follow_up_captures = self._capture_moves_for_piece(self.active_chain_capture_pos, piece)
            if move not in follow_up_captures:
                return MoveResult(move=None, valid=False, message="Illegal capture continuation.")
            allowed_captures = follow_up_captures
            all_simple_moves = []
            is_capture_possible = bool(follow_up_captures)
        else:
            allowed_captures, all_simple_moves = self._get_all_player_moves(self.current_player)
            is_capture_possible = bool(allowed_captures)

        is_move_a_capture = move in allowed_captures
        is_move_a_simple = move in all_simple_moves if not self.active_chain_capture_pos else False

        if not is_move_a_capture and not is_move_a_simple:
            return MoveResult(move=None, valid=False, message="Illegal move.")

        # Apply the move to the board
        start_piece = self.board.get(move.start)
        if start_piece is None:
            return MoveResult(move=None, valid=False, message="Illegal move: no piece at start.")

        was_king = start_piece.is_king
        self.board.move_piece(move)
        end_piece = self.board.get(move.end)
        became_king = end_piece is not None and end_piece.is_king and not was_king
        self.history.append(move)

        penalty_applied = False
        lost_pieces = 0
        lost_kings = 0

        # Apply penalty if a simple move was made when a capture was possible
        if is_move_a_simple and is_capture_possible:
            pieces_to_huff = {c.start for c in allowed_captures}
            for pos in pieces_to_huff:
                # If the penalized piece just moved away from its start square, try both its original and new square.
                candidate_positions = (pos, move.end) if pos == move.start else (pos,)
                for remove_pos in candidate_positions:
                    removed_piece = self.board.get(remove_pos)
                    if removed_piece:
                        lost_pieces += 1
                        if removed_piece.is_king:
                            lost_kings += 1
                    self.board.remove(remove_pos)
            penalty_applied = True

        # Determine next player and chain capture state
        should_switch_player = True
        if is_move_a_capture and end_piece is not None:
            follow_up_captures = self._capture_moves_for_piece(move.end, end_piece)
            if follow_up_captures:
                self.active_chain_capture_pos = move.end
                should_switch_player = False  # Turn continues

        if should_switch_player:
            self.active_chain_capture_pos = None  # End any potential chain
            self.current_player = self.current_player.opponent()

        return MoveResult(
            move=move,
            valid=True,
            penalty=penalty_applied,
            penalty_lost_pieces=lost_pieces,
            penalty_lost_kings=lost_kings,
            message="Move applied.",
            capture_count=move.capture_count,
            became_king=became_king,
            next_player=self.current_player,
        )

    def is_game_over(self) -> bool:
        return len(self.get_legal_moves()) == 0

    def winner(self) -> Optional[PlayerColor]:
        if not self.is_game_over():
            return None
        return self.current_player.opponent()

    def get_current_state_representation(self) -> tuple:
        """Returns a hashable representation of the current state (board, player, chain_pos)."""
        return (self.board.serialize_to_tuple(), self.current_player, self.active_chain_capture_pos)

    def get_reward(
        self, player_that_moved: PlayerColor, move_result: MoveResult, is_game_over: bool, winner: Optional[PlayerColor]
    ) -> float:
        """Returns a reward for RL algorithms based on a move."""
        if isinstance(move_result.move, EndTurnMove):
            return -0.1 # Small cost for ending a turn

        if not move_result.valid and not move_result.penalty:
            return -100.0

        if move_result.penalty:
            # Stronger penalty; kings cost extra.
            men_lost = move_result.penalty_lost_pieces - move_result.penalty_lost_kings
            kings_lost = move_result.penalty_lost_kings
            return -25.0 - 10.0 * men_lost - 25.0 * kings_lost

        if is_game_over:
            if winner is None:  # Draw
                return 0.0
            return 1000.0 if winner == player_that_moved else -200.0

        reward = 0.0
        reward += move_result.capture_count * 10.0
        if move_result.became_king:
            reward += 10.0

        reward -= 1  # Step cost
        return reward

    def as_state(self) -> dict:
        return {
            "board": self.board.serialize(),
            "current_player": self.current_player.name,
            "legal_moves": [self._move_to_dict(m) for m in self.get_legal_moves()],
            "history": [self._move_to_dict(m) for m in self.history],
        }

    def _move_to_dict(self, move: Move) -> dict:
        return {
            "path": list(move.path),
            "captured": list(move.captured),
            "is_capture": move.is_capture,
            "capture_count": move.capture_count,
        }
