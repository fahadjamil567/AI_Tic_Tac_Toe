import random
import numpy as np
from collections import defaultdict
import pickle

class QLearningAgent:
    """
    Constructive tabular Q-Learning agent for Tic-Tac-Toe.
    State: string of 9 chars '0'=empty, '1'=X, '2'=O
    Q[state] -> np.array(9) of action values
    """
    def __init__(self, alpha=0.6, gamma=0.95,
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.999992):
        self.Q = defaultdict(lambda: np.zeros(9, dtype=float))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

    def policy(self, state, available_actions):
        """Epsilon-greedy: choose action index (0..8) among available_actions."""
        if random.random() < self.epsilon:
            return random.choice(available_actions)
        q = self.Q[state]
        # pick max among available (random tie-break)
        q_vals = [(a, q[a]) for a in available_actions]
        maxv = max(q_vals, key=lambda x: x[1])[1]
        best = [a for a,v in q_vals if v == maxv]
        return random.choice(best)

    def update(self, s, a, r, s_next, available_next):
        """Standard Q-learning update for (s,a) -> r + gamma * max_a' Q(s',a')."""
        q_sa = self.Q[s][a]
        max_next = 0.0
        if available_next:
            max_next = max(self.Q[s_next][a2] for a2 in available_next)
        self.Q[s][a] = q_sa + self.alpha * (r + self.gamma * max_next - q_sa)

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            if self.epsilon < self.epsilon_min:
                self.epsilon = self.epsilon_min

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(dict(self.Q), f)

    def load(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.Q = defaultdict(lambda: np.zeros(9, dtype=float), data)
