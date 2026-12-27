# Maze Runner – Training an AI Agent using Q-Learning

## Project Overview

Maze Runner is a Reinforcement Learning project in which an AI agent learns to navigate a grid-based maze using the Q-Learning algorithm.

The maze contains:
- Open paths (0)
- Obstacles (1)
- Starting position (0, 0)
- Target position (4, 4)

The agent can move in four directions: right, left, down and up. It learns to reach the target while avoiding obstacles through repeated interaction with the environment.

## Technologies Used

- Python
- NumPy
- Matplotlib
- Random module

## Q-Learning Algorithm

Q-Learning is a model-free Reinforcement Learning algorithm that helps an agent learn the best action to take in a particular state.

A Q-table stores the estimated value of each action for every state.

The agent uses an epsilon-greedy strategy:
- **Exploration:** Choosing a random action.
- **Exploitation:** Choosing the action with the highest Q-value.

The Q-value is updated using:

`Q(s,a) = Q(s,a) + alpha * [reward + gamma * max Q(s',a') - Q(s,a)]`

## Reward System

- +100 for reaching the target.
- -10 for attempting an invalid move.
- -5 for a valid move that does not reach the target.

The negative step reward encourages the agent to find shorter paths.

## Hyperparameters

- Learning rate (alpha): 0.1
- Discount factor (gamma): 0.9
- Initial exploration rate (epsilon): 1.0
- Epsilon decay: 0.995
- Minimum epsilon: 0.05
- Number of episodes: 1000
- Maximum steps per episode: 100

## Training Results

In one recorded training run:

- Successful episodes: **986 / 1000**
- Overall success rate: **98.6%**
- Average steps in successful episodes: **11.30**
- Success rate during the final 900 episodes: **100%**

Results may vary between runs because the agent uses random exploration.

## Visualizations

### 1. Learned Maze Path

![Learned Maze Path](screenshots/learned_maze_path.png)

### 2. Before and After Learning

![Before and After Learning](screenshots/before_after_learning.png)

### 3. Learning Progress

![Learning Progress](screenshots/learning_progress.png)

### 4. Success Rate During Training

![Success Rate During Training](screenshots/success_rate_training.png)

### 5. Success Rate Comparison

![Success Rate Comparison](screenshots/success_rate_comparison.png)

### 6. Q-Learning Experiments

![Q-Learning Experiments](screenshots/qlearning_experiments.png)

## Installation

Install the required libraries using:

```bash
pip install -r requirements.txt
```

## How to Run

1. Download or clone the project.
2. Open the project folder in VS Code.
3. Install the required libraries.
4. Run:

```bash
python maze.py
```

The agent trains for 1000 episodes and displays the maze path, learning progress, success rate and comparison visualizations. The script also runs separate hyperparameter experiments.

## Experiments

Eight configurations were tested using independent Q-tables.

| Experiment | Average Steps | Success Rate |
|---|---:|---:|
| Alpha 0.01 | 8.48 | 100% |
| Alpha 0.1 | 8.36 | 100% |
| Alpha 0.5 | 8.31 | 100% |
| Gamma 0.5 | 8.31 | 100% |
| Gamma 0.9 | 8.46 | 100% |
| Epsilon 0.5 | 8.43 | 100% |
| Reward -1 | 8.36 | 100% |
| Baseline | 8.33 | 100% |

These results are from one experiment run. Results may vary because of random exploration.

## Evaluation

The agent's performance is evaluated using:

- Number of successful episodes.
- Average steps taken to reach the target.
- Success rate.
- Learning progress over episodes.

## Limitations

- The maze is a fixed 5x5 grid.
- The Q-table is suitable for small discrete environments.
- The agent may require more training for larger and more complex mazes.
- Results may vary due to randomness.

## Technical Report

See [Technical_Report.md](Technical_Report.md) for the detailed explanation of the algorithm, reward system, hyperparameters, experiments and observations.

## Conclusion

This project demonstrates how an AI agent can learn to navigate a maze through trial and error using Reinforcement Learning and Q-Learning. It shows how rewards, penalties and exploration help an agent gradually improve its decisions.
