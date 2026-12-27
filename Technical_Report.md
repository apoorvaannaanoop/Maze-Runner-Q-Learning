# Maze Runner: Training an AI Agent Using Q-Learning

## 1. Introduction

The objective of this project is to train an AI agent to navigate through a 5×5 maze and reach a predefined target while avoiding obstacles.

The project uses Reinforcement Learning, specifically the Q-Learning algorithm. The agent learns through trial and error by receiving rewards and penalties for its actions.

## 2. Environment Description

- Maze size: 5×5
- Starting position: (0, 0)
- Target position: (4, 4)
- Obstacles: Represented by 1
- Free paths: Represented by 0

The agent can perform four actions:
- Move right
- Move left
- Move down
- Move up

## 3. Reward System

The agent receives rewards based on its actions:

| Condition | Reward |
|---|---:|
| Reaches the target | +100 |
| Attempts an invalid move | -10 |
| Makes a valid move | -5 |

This reward system encourages the agent to reach the target while avoiding invalid moves and unnecessary movement.

## 4. Q-Learning Algorithm

Q-Learning is a model-free Reinforcement Learning algorithm. It helps an agent learn the best action to take in a particular state.

The Q-table stores the estimated value of taking each action from each state.

The Q-value update equation is:

Q(s,a) = Q(s,a) + α [r + γ max Q(s',a') - Q(s,a)]

Where:

- Q(s,a): Current Q-value
- α: Learning rate
- r: Reward received
- γ: Discount factor
- s': New state
- max Q(s',a'): Best estimated future reward

The agent uses an epsilon-greedy strategy to balance exploration and exploitation.

## 5. Hyperparameters

| Parameter | Value |
|---|---:|
| Learning rate (alpha) | 0.1 |
| Discount factor (gamma) | 0.9 |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.05 |
| Epsilon decay | 0.995 |
| Training episodes | 1000 |
| Maximum steps per episode | 100 |

## 6. Training Results

The agent successfully reached the target in 986 out of 1000 episodes.

- Overall success rate: 98.6%
- Average successful steps: 11.30
- Success rate in the final 900 episodes: 100%

### Learning Progress

| Episodes | Average steps | Success rate |
|---|---:|---:|
| 1–100 | 40.02 | 86% |
| 101–200 | 14.01 | 100% |
| 201–300 | 11.04 | 100% |
| 301–400 | 9.42 | 100% |
| 401–500 | 8.93 | 100% |
| 501–600 | 8.49 | 100% |
| 601–700 | 8.29 | 100% |
| 701–800 | 8.54 | 100% |
| 801–900 | 8.31 | 100% |
| 901–1000 | 8.32 | 100% |

The results show that the agent improved its navigation performance as training progressed.

## 7. Hyperparameter Experiments

Different hyperparameter configurations were tested using separate Q-tables and training runs.

| Experiment | Average steps | Success rate |
|---|---:|---:|
| Alpha 0.01 | 8.48 | 100% |
| Alpha 0.1 | 8.36 | 100% |
| Alpha 0.5 | 8.31 | 100% |
| Gamma 0.5 | 8.31 | 100% |
| Gamma 0.9 | 8.46 | 100% |
| Epsilon 0.5 | 8.43 | 100% |
| Reward -1 | 8.36 | 100% |
| Baseline | 8.33 | 100% |

### Observations

- All tested configurations achieved a 100% success rate in their final 100 episodes.
- Average steps were relatively similar across configurations.
- Alpha 0.5 and Gamma 0.5 produced the lowest average steps in this particular run.
- The results can vary because the algorithm uses random exploration.

## 8. Visualizations

The project generates the following visualizations:

1. Maze showing the learned path.
2. Learning progress graph showing average steps.
3. Success-rate graph during training.
4. Comparison between a random path and the learned path.
5. Hyperparameter experiment comparison graphs.

## 9. Limitations

- The maze has a fixed size of 5×5.
- The environment contains a fixed set of obstacles.
- The Q-table approach is suitable for small, discrete state spaces but may not scale well to large environments.
- Random exploration can cause variations in training results.

## 10. Conclusion

This project demonstrates how Q-Learning can train an AI agent to navigate a maze through trial and error.

The agent learned to reach the target consistently, achieving a 98.6% overall success rate during the main training run. The experiment results also demonstrate how different hyperparameter configurations affect learning performance.

Through this project, the concepts of Reinforcement Learning, Q-tables, reward systems, exploration, exploitation, and hyperparameter tuning were explored and implemented using Python, NumPy, and Matplotlib.
