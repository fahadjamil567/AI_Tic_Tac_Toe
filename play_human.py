from environment import TicTacToe

def play_human_vs_agent(agent, human_is_X=True):
    env = TicTacToe()
    s = env.reset()
    env.render()

    while True:
        if (env.current_player == 1 and human_is_X) or (env.current_player == 2 and not human_is_X):

            print("Your turn.")
            print("Available:", env.available_actions())

            try:
                a = int(input("Enter move (0-8): "))
            except:
                print("Invalid input.")
                continue

            if a not in env.available_actions():
                print("Invalid move. Try again.")
                continue

            s, r, done, info = env.step(a)

        else:
            a = agent.policy(s, env.available_actions())
            print("Agent plays:", a)
            s, r, done, info = env.step(a)

        env.render()

        if done:
            if info['winner'] == 0:
                print("Game Over — Draw")
            elif info['winner'] == 1:
                print("X wins!")
            else:
                print("O wins!")
            break

if __name__ == '__main__':
    from agent import QLearningAgent
    a = QLearningAgent()
    try:
        a.load('qtable.pkl')
    except:
        print("No qtable.pkl found.")
    else:
        play_human_vs_agent(a, human_is_X=False)
