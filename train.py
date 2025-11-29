import time
import random
import matplotlib.pyplot as plt
from environment import TicTacToe
from agent import QLearningAgent


# ---------------------------------------------------------
# Evaluate trained agent against a RANDOM player
# ---------------------------------------------------------
def play_against_random(agent, games=1000):
    results = []

    for _ in range(games):
        env = TicTacToe()
        state = env.reset()

        while True:
            if env.current_player == 1:     # Agent = Player X
                action = agent.policy(state, env.available_actions())
                state, reward, done, info = env.step(action)
            else:
                action = random.choice(env.available_actions())  # Random opponent
                state, reward, done, info = env.step(action)

            if done:
                results.append(info["winner"])
                break

    return results


# ---------------------------------------------------------
# Training with SELF-PLAY Q-learning
# ---------------------------------------------------------
def train_self_play(episodes=200000, eval_every=20000, save_path="qtable.pkl"):

    env = TicTacToe()
    agent = QLearningAgent(
        alpha=0.6,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.999992
    )

    stats = {"episodes": [], "win_X": [], "win_O": [], "draws": []}

    # -----------------------------------------------------
    # Single training episode using self-play
    # -----------------------------------------------------
    def play_episode():
        state = env.reset()
        trajectory = []

        while True:
            available = env.available_actions()
            action = agent.policy(state, available)
            player = env.current_player

            next_state, reward, done, info = env.step(action)

            trajectory.append((player, state, action, next_state, done))

            if done:
                break

            state = next_state

        final_winner = info["winner"]

        # -------------------------------------------------
        # Reward propagation backward through entire episode
        # -------------------------------------------------
        for (player, s, a, s_next, done_flag) in reversed(trajectory):

            if final_winner == 0:
                reward = 0
            else:
                reward = 10 if player == final_winner else -10

            next_available = [i for i, ch in enumerate(s_next) if ch == '0']

            agent.update(s, a, reward, s_next, next_available)

        agent.decay_epsilon()
        return final_winner

    # ---------------------------------------------------------
    # MAIN TRAINING LOOP
    # ---------------------------------------------------------
    for ep in range(1, episodes + 1):

        play_episode()

        # Evaluate every interval
        if ep % eval_every == 0 or ep == 1 or ep == episodes:
            outcome = play_against_random(agent, games=1000)

            winX = outcome.count(1)
            winO = outcome.count(2)
            draws = outcome.count(0)

            stats["episodes"].append(ep)
            stats["win_X"].append(winX)
            stats["win_O"].append(winO)
            stats["draws"].append(draws)

            print(f"[EP {ep}] VS Random — X={winX}, O={winO}, D={draws}, eps={agent.epsilon:.5f}")

    agent.save(save_path)
    return agent, stats


# ---------------------------------------------------------
# Execute training + plot results
# ---------------------------------------------------------
if __name__ == "__main__":
    start = time.time()

    agent, stats = train_self_play(
        episodes=50000,
        eval_every=10000,
        save_path="qtable.pkl"
    )

    print(f"\nTraining finished in {time.time() - start:.1f} seconds\n")

    # ------------------- Plot training curves -------------------
    plt.figure(figsize=(9, 5))
    plt.plot(stats["episodes"], stats["win_X"], label="X Wins")
    plt.plot(stats["episodes"], stats["win_O"], label="O Wins")
    plt.plot(stats["episodes"], stats["draws"], label="Draws")
    plt.xlabel("Episodes")
    plt.ylabel("Results out of 1000 games")
    plt.title("Performance vs Random Player During Training")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
