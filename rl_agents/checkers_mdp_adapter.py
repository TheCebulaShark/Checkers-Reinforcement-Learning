from __future__ import annotations
from typing import List, Dict, Tuple, Any

from checkers_env.game import CheckersGame, Move, PlayerColor

State = Tuple[Any, ...]
Action = Move

class CheckersMDPAdapter:
    def __init__(self, board_size: int, known_states: List[State]):
        if not known_states:
            raise ValueError("CheckersMDPAdapter requires a non-empty list of known states.")
        self.board_size = board_size
        self._known_states = known_states
        self._game_cache: Dict[State, CheckersGame] = {}

    def _get_game_from_state(self, state: State) -> CheckersGame:
        """Helper to get or create a game object from a state representation."""
        if state not in self._game_cache:
            self._game_cache[state] = CheckersGame.from_representation(state, self.board_size)
        return self._game_cache[state].clone()

    def get_all_states(self) -> List[State]:
        """Returns the subset of states this MDP instance knows about."""
        return self._known_states

    def get_possible_actions(self, state: State) -> List[Action]:
        """Returns legal moves for a given state."""
        game = self._get_game_from_state(state)
        return game.get_legal_moves()

    def get_next_states(self, state: State, action: Action) -> Dict[State, float]:
        """Returns the single next state with probability 1.0, as checkers is deterministic."""
        if not isinstance(action, Move):
            raise TypeError(f"Action must be a Move object, not {type(action)}")
            
        game = self._get_game_from_state(state)
        game.apply_move(action)
        next_state = game.get_current_state_representation()
        return {next_state: 1.0}

    def get_reward(self, state: State, action: Action, next_state: State) -> float:
        """Calculates the reward for transitioning from state to next_state via action."""
        game = self._get_game_from_state(state)
        player_that_moved = game.current_player
        move_result = game.apply_move(action)
        is_done = game.is_game_over()
        winner = game.winner() if is_done else None
        return game.get_reward(player_that_moved, move_result, is_done, winner)