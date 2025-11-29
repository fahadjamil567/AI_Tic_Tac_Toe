import random
import numpy as np
import pickle

class QLearningAgent:
    def __init__(self, alpha=0.5, gamma=0.9, epsilon=1.0, epsilon_decay=0.9995, epsilon_min=0.05):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.qtable = {}

    # --- Encode board as simple string for dictionary ---
    def encode(self, board):
        return ''.join(board)

    # --- SYMMETRY TRANSFORMATIONS ---
    def rotate(self, board):
        return [
            board[6], board[3], board[0],
            board[7], board[4], board[1],
            board[8], board[5], board[2]
        ]

    def reflect(self, board):
        return [
            board[2], board[1], board[0],
            board[5], board[4], board[3],
            board[8], board[7], board[6]
        ]

    def get_symmetry_states(self, board):
        states = []
        b = board[:]
        for _ in range(4):
            states.append(b)
            states.append(self.reflect(b))
            b = self.rotate(b)
        unique = {self.encode(s) for s in states}
        return list(unique)

    # --- Initialize Q-values lazily ---
    def get_qvalues(self, state, valid_actions):
        if state not in self.qtable:
            self.qtable[state] = {a: 0.0 for a in valid_actions}
        return self.qtable[state]

    # --- ε-greedy action selection ---
    def choose_action(self, board, valid_actions):
        state = self.encode(board)
        qvalues = self.get_qvalues(state, valid_actions)

        if random.random() < self.epsilon:
            return random.choice(valid_actions)

        return max(qvalues, key=qvalues.get)

    # --- Update Q-value + symmetry augmentation ---
    def update(self, board, action, reward, next_board, next_valid_actions):
        state = self.encode(board)
        next_state = self.encode(next_board)

        self.get_qvalues(state, [action])

        if next_valid_actions:
            max_next_q = max(self.get_qvalues(next_state, next_valid_actions).values())
        else:
            max_next_q = 0

        old_q = self.qtable[state][action]
        new_q = old_q + self.alpha * (reward + self.gamma * max_next_q - old_q)

        # Update the original
        self.qtable[state][action] = new_q

        # Update symmetric versions
        for sym_state in self.get_symmetry_states(board):
            if sym_state not in self.qtable:
                self.qtable[sym_state] = {action: new_q}
            else:
                self.qtable[sym_state][action] = new_q

        # Epsilon decay
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, filename="qtable.pkl"):
        with open(filename, "wb") as f:
            pickle.dump(self.qtable, f)

    def load(self, filename="qtable.pkl"):
        with open(filename, "rb") as f:
            self.qtable = pickle.load(f)
