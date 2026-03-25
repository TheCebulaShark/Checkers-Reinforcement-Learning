import random
from collections import defaultdict

class ExpectedSARSAAgent:
    def __init__(self, alpha, epsilon, discount, get_legal_actions):
        self.get_legal_actions = get_legal_actions
        self._qvalues = defaultdict(lambda: defaultdict(lambda: 0))
        self.alpha = alpha
        self.epsilon = epsilon
        self.discount = discount

    def get_qvalue(self, state, action):
        """ Returns Q(state,action) """
        return self._qvalues[state][action]

    def set_qvalue(self, state, action, value):
        """ Sets the Qvalue for [state,action] to the given value """
        self._qvalues[state][action] = value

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

        values = [self.get_qvalue(state, action) for action in possible_actions]
        max_value = max(values)

        return max_value
    
    def _policy_action_probs(self, state):
        """
        Return epsilon-greedy action probabilities for a given state.
        The (1 - epsilon) mass is split evenly across all greedy (max-Q) actions.
        """
        possible_actions = self.get_legal_actions(state)
        if not possible_actions:
            return {}

        # Find greedy (max-Q) actions
        q_values = [self.get_qvalue(state, a) for a in possible_actions]
        max_q = max(q_values)
        actions = [a for a, q in zip(possible_actions, q_values) if q == max_q]

        n_actions = len(possible_actions)
        n_greedy = len(actions)

        # Start with uniform exploration mass over all actions.
        probs = {a: self.epsilon / n_actions for a in possible_actions}

        # Distribute the exploitation mass evenly across greedy actions.
        share = (1.0 - self.epsilon) / n_greedy
        for a in actions:
            probs[a] += share

        return probs

    def update(self, state, action, reward, next_state):
        """
        Update Q-Value based on formula:
           Q(s,a) := (1 - alpha) * Q(s,a) + alpha * (r + gamma * \sum_a \pi(a|s') Q(s', a))
        """

        # agent parameters
        gamma = self.discount
        learning_rate = self.alpha

        action_probs = self._policy_action_probs(next_state)
        expected_q_next = sum(self.get_qvalue(next_state, a) * p for a, p in action_probs.items())

        old_q = self.get_qvalue(state, action)
        target = reward + gamma * expected_q_next
        new_q = old_q + learning_rate * (target - old_q)
        self.set_qvalue(state, action, new_q)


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

        chosen_action = random.choice(possible_actions) if random.random() < epsilon else self.get_best_action(state)    

        return chosen_action

    def turn_off_learning(self):
        """
        Function turns off agent learning.
        """
        self.epsilon = 0
        self.alpha = 0
    