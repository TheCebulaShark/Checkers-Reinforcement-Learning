import random
from collections import defaultdict

class DQLearningAgent:
    def __init__(self, alpha, epsilon, discount, get_legal_actions):
        """
        Double Q-Learning Agent
        based on https://inst.eecs.berkeley.edu/~cs188/sp19/projects.html
        """

        self.get_legal_actions = get_legal_actions
        self._qvaluesA = defaultdict(lambda: defaultdict(lambda: 0))
        self._qvaluesB = defaultdict(lambda: defaultdict(lambda: 0))
        self.alpha = alpha
        self.epsilon = epsilon
        self.discount = discount
        
    def get_qvalue(self, state, action):
        """ Returns Q(state,action) """
        return self._qvaluesA[state][action] + self._qvaluesB[state][action] 

    def update(self, state, action, reward, next_state):
        """
        Update Q-Value.
        """

        # agent parameters
        gamma = self.discount
        learning_rate = self.alpha

        next_actions = self.get_legal_actions(next_state)

        if random.random() < 0.5:
            # update Q1 using argmax over Q1 and bootstrap from Q2
            if next_actions:
                q1_vals = [self._qvaluesA[next_state][a] for a in next_actions]
                max_q1 = max(q1_vals)
                best_as_q1 = [a for a, q in zip(next_actions, q1_vals) if q == max_q1]
                a_star = random.choice(best_as_q1)
                bootstrap = self._qvaluesB[next_state][a_star]
            else:
                bootstrap = 0.0

            old = self._qvaluesA[state][action]
            target = reward + gamma * bootstrap
            self._qvaluesA[state][action] = old + learning_rate * (target - old)

        else:
            # update Q2 using argmax over Q2 and bootstrap from Q1
            if next_actions:
                q2_vals = [self._qvaluesB[next_state][a] for a in next_actions]
                max_q2 = max(q2_vals)
                best_as_q2 = [a for a, q in zip(next_actions, q2_vals) if q == max_q2]
                a_star = random.choice(best_as_q2)
                bootstrap = self._qvaluesA[next_state][a_star]
            else:
                bootstrap = 0.0

            old = self._qvaluesB[state][action]
            target = reward + gamma * bootstrap
            self._qvaluesB[state][action] = old + learning_rate * (target - old)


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
            return random.choice(possible_actions)

        q_sum = [self.get_qvalue(state, a) for a in possible_actions]
        max_q = max(q_sum)
        best_actions = [a for a, q in zip(possible_actions, q_sum) if q == max_q]   
        chosen_action = random.choice(best_actions)

        return chosen_action

    def turn_off_learning(self):
        self.epsilon = 0
        self.alpha = 0
