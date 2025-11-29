import random
from environment import TicTacToe

def evaluate_agent(agent, games=500, verbose=False):
    wins = draws = losses = 0
    for _ in range(games):
        env = TicTacToe()
        s = env.reset()
        while True:
            if env.current_player == 1:
                a = agent.policy(s, env.available_actions())
                s, r, done, info = env.step(a)
            else:
                a = random.choice(env.available_actions())
                s, r, done, info = env.step(a)

            if done:
                if info['winner'] == 1:
                    wins += 1
                elif info['winner'] == 2:
                    losses += 1
                else:
                    draws += 1
                break

    if verbose:
        print(f"[EVAL] out of {games}: X wins={wins}, O wins={losses}, draws={draws}")
    return wins, draws, losses

if __name__ == '__main__':
    from agent import QLearningAgent
    a = QLearningAgent()
    try:
        a.load('qtable.pkl')
    except:
        print("No qtable.pkl found — train first.")
    else:
        evaluate_agent(a, games=500, verbose=True)
