import random
from collections import defaultdict


class SARSALambdaAgent:
    def __init__(self, alpha, epsilon, discount, get_legal_actions, lambda_value):
        """
        SARSA Lambda Agent
        based on https://inst.eecs.berkeley.edu/~cs188/sp19/projects.html
        """

        self.get_legal_actions = get_legal_actions
        self._qvalues = defaultdict(lambda: defaultdict(lambda: 0))
        self._evalues = defaultdict(lambda: defaultdict(lambda: 0))
        self.alpha = alpha
        self.epsilon = epsilon
        self.discount = discount
        self.lambda_value = lambda_value

    def get_qvalue(self, state, action):
        """ Returns Q(state,action) """
        return self._qvalues[state][action]

    def set_qvalue(self, state, action, value):
        """ Sets the Qvalue for [state,action] to the given value """
        self._qvalues[state][action] = value

    def reset(self):
        self._evalues = defaultdict(lambda: defaultdict(lambda: 0))

    def get_value(self, state):
        """
        Compute your agent's estimate of V(s) using current q-values
        V(s) = max_over_action Q(state,action) over possible actions.
        Note: q-values can be negative.
        """
        possible_actions = self.get_legal_actions(state)

        # If there are no legal actions, return 0.0
        if len(possible_actions) == 0:
            return 0.0

        values = [self.get_qvalue(state, a) for a in possible_actions]

        return max(values)
    
    def _update_traces(self, state, action):
        """
        Accumulating eligibility traces:
          - decay all traces: e <- (gamma * lambda) * e
          - increment current pair: e(state, action) += 1
        """
        decay = self.discount * self.lambda_value

        # decay all existing traces
        for s in list(self._evalues.keys()):
            for a in list(self._evalues[s].keys()):
                self._evalues[s][a] *= decay

        # accumulate trace for current (s,a)
        self._evalues[state][action] += 1.0

    def update(self, state, action, reward, next_state):
        """
        Update Q-Value and traces.
        """

        # agent parameters
        gamma = self.discount
        learning_rate = self.alpha
        lamda = self.lambda_value

        possible_next = self.get_legal_actions(next_state)
        next_action = None if not possible_next else (
            random.choice(possible_next) if random.random() < self.epsilon else self.get_best_action(next_state)
        )

        # TD error δ_t
        next_q = 0.0 if next_action is None else self.get_qvalue(next_state, next_action)
        td_error = reward + gamma * next_q - self.get_qvalue(state, action)

        # update traces (decay + accumulate current)
        self._update_traces(state, action)

        # update all Q using eligibility traces
        for s in list(self._evalues.keys()):
            for a in list(self._evalues[s].keys()):
                old_q = self.get_qvalue(s, a)
                self.set_qvalue(s, a, old_q + learning_rate * td_error * self._evalues[s][a])

        return next_action

    def get_best_action(self, state):
        """
        Compute the best action to take in a state (using current q-values).
        """
        possible_actions = self.get_legal_actions(state)

        # If there are no legal actions, return None
        if len(possible_actions) == 0:
            return None

        q_vals = [self.get_qvalue(state, a) for a in possible_actions]
        max_q = max(q_vals)
        best_actions = [a for a, q in zip(possible_actions, q_vals) if q == max_q]
        best_action = random.choice(best_actions)

        return best_action

    def get_action(self, state):
        """
        Compute the action to take in the current state, including exploration.
        With probability self.epsilon, we should take a random action.
            otherwise - the best policy action (self.get_best_action).
        """

        # Pick Action
        possible_actions = self.get_legal_actions(state)

        # If there are no legal actions, return None
        if len(possible_actions) == 0:
            return None

        # agent parameters:
        epsilon = self.epsilon

        if random.random() < epsilon:
            chosen_action = random.choice(possible_actions)
        else:
            chosen_action = self.get_best_action(state)      

        return chosen_action

    def turn_off_learning(self):
        self.epsilon = 0
        self.alpha = 0

    def display_qvalues(self):
        for s in self._qvalues:
            print("State: " + str(s) + " " + str(self._qvalues[s]))
