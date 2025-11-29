🧠 Tic-Tac-Toe Reinforcement Learning Agent

A reinforcement-learning based Tic-Tac-Toe AI that learns only from experience, does NOT pre-generate all possible states, explores only valid moves at each step, and applies state transformations (rotations + flips) to update Q-values more effectively.

The AI becomes smarter over time through Q-Learning, and training progress is visualized using Win/Draw/Loss curves.

⭐ Features

✔️ Q-Learning agent that improves with experience
✔️ No pre-generated state-space
✔️ Only valid moves are considered
✔️ State symmetry handling (rotations + flips)
✔️ Live training curves (Win / Draw / Loss)
✔️ Human vs AI gameplay
✔️ Simple modular code
✔️ Lightweight dependencies

📁 Project Structure
tic_tac_toe_rl/
│── agent.py              # Q-learning agent
│── environment.py        # Tic-Tac-Toe environment
│── train.py              # Training loop + plots
│── evaluate.py           # Evaluation (AI vs AI)
│── play_human.py         # Play against the trained AI
│── qlearning_full.py     # Single-file version (optional)
│── requirements.txt      # Dependencies
└── README.md             # Documentation

📦 Installation

1️⃣ Clone the repository

git clone https://github.com/YOUR_USERNAME/tic_tac_toe_rl.git
cd tic_tac_toe_rl


2️⃣ Install requirements

pip install -r requirements.txt

🚀 Training the AI

Run the training script:

python train.py


During training it will:

Play thousands of self-play games

Update Q-values

Apply state rotations + flips before saving rewards

Generate training graphs:

✔ Win-rate
✔ Draw-rate
✔ Loss-rate

📈 These graphs will be saved as:

training_results.png

🧪 Evaluate AI Performance

To let the AI play against itself or measure win/draw/loss statistics:

python evaluate.py

🎮 Play Against the AI

After training, run:

python play_human.py


You will be prompted to enter moves by selecting cell numbers:

 1 | 2 | 3
 4 | 5 | 6
 7 | 8 | 9


The AI uses the learned Q-table, so the more it was trained, the smarter it behaves.

🧬 How the AI Learns
It follows these rules:

Only considers valid moves

Learns from experience only

Uses Q-Learning update rule

Applies board transformations (rotation + mirroring)
→ This multiplies the learning effect
→ AI generalizes faster

Reward system:
Result	Reward
AI wins	+1
Draw	0
AI loses	−1
🧠 Q-Learning Formula
𝑄
(
𝑠
,
𝑎
)
←
𝑄
(
𝑠
,
𝑎
)
+
𝛼
(
𝑟
+
𝛾
max
⁡
𝑎
′
𝑄
(
𝑠
′
,
𝑎
′
)
−
𝑄
(
𝑠
,
𝑎
)
)
Q(s,a)←Q(s,a)+α(r+γ
a
′
max
	​

Q(s
′
,a
′
)−Q(s,a))
📷 Training Plot Example (auto-generated)

The script will save something like this:

training_results.png


A graph showing:

Increasing win-rate

Decreasing loss-rate

Draw stabilizing

🛠 Requirements

requirements.txt already includes:

numpy
matplotlib


(Optional for advanced logging):

tqdm

📘 License

This project is released under the MIT License — free to use, modify, and distribute.

🙌 Contributing

Pull requests are welcome!
If you want to add features (GUI, Deep Q-Learning, minimax comparison), feel free.