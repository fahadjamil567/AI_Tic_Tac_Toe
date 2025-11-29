class TicTacToe:
    """
    Environment for constructive RL.
    Board is represented as '0','1','2':
       0 = empty
       1 = X
       2 = O
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.board = ['0'] * 9
        self.current_player = 1  # X starts
        return self.state()

    def state(self):
        return ''.join(self.board)

    def available_actions(self):
        return [i for i in range(9) if self.board[i] == '0']

    def check_winner(self, b):
        wins = [
            (0,1,2),(3,4,5),(6,7,8),
            (0,3,6),(1,4,7),(2,5,8),
            (0,4,8),(2,4,6)
        ]
        for a,b,c in wins:
            if self.board[a] != '0' and self.board[a] == self.board[b] == self.board[c]:
                return int(self.board[a])  # 1 or 2
        if '0' not in self.board:
            return 0  # draw
        return None  # not finished

    def step(self, action):
        """Take action for current_player."""
        self.board[action] = str(self.current_player)
        winner = self.check_winner(self.board)

        done = winner is not None
        reward = 0  # reward handled in training later

        info = {'winner': winner}

        # Switch turn only if game isn't over
        if not done:
            self.current_player = 2 if self.current_player == 1 else 1

        return self.state(), reward, done, info

    def render(self):
        symbols = {'0':'-', '1':'X', '2':'O'}
        brd = [symbols[x] for x in self.board]
        print("\n")
        print(brd[0], brd[1], brd[2])
        print(brd[3], brd[4], brd[5])
        print(brd[6], brd[7], brd[8])
        print("\n")
