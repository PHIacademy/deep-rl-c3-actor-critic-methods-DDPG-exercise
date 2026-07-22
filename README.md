# DDPG on Pendulum

This repository contains an implementation of **DDPG (Deep Deterministic Policy Gradient)**, an off-policy actor-critic algorithm for continuous action spaces, trained on OpenAI Gym's `Pendulum-v0` environment using PyTorch.

## Contents

| File | Description |
|---|---|
| [`DDPG.ipynb`](DDPG.ipynb) | Jupyter notebook implementing and training the DDPG agent on Pendulum-v0. |
| [`ddpg_agent.py`](ddpg_agent.py) | Agent class with the replay buffer, OUNoise, and soft-update logic. |
| [`model.py`](model.py) | Neural network definitions for the Actor and Critic. |
| [`ddpg_explained.md`](ddpg_explained.md) | Detailed walkthrough mapping the math of DDPG to the code, line by line. |

## About the Exercise

The goal is to train an agent to swing a pendulum upright and keep it balanced by applying a continuous torque in the range `[-2, 2]`. Unlike CartPole — which has only two discrete actions — Pendulum requires a **continuous action**, making it unsuitable for DQN-style methods that select actions by taking an argmax over a finite set.

The notebook:
1. Instantiates the `Pendulum-v0` environment and an `Agent` with `state_size=3` and `action_size=1`.
2. Runs the `ddpg()` training loop, which collects transitions, stores them in a replay buffer, and trains both the actor and critic using random mini-batches.
3. Plots episode scores over training.
4. Includes a cell to load the saved checkpoints and watch the trained agent act without noise.

## Why DDPG?

Policy gradient methods like REINFORCE work by adjusting action probabilities — but that requires a probability *distribution* over actions, which only makes sense for a finite, discrete set. In a **continuous action space**, there are infinitely many possible actions; you can't enumerate them, and you can't take an argmax over them.

DDPG solves this with an **actor** network that directly outputs a single real-valued action vector — a deterministic mapping $\mu_\theta(s)$ from state to action. The **critic** then evaluates that action by estimating $Q(s, a)$. Because the actor's output is a differentiable function, the critic's gradient with respect to the action flows directly into the actor, telling it how to adjust its output to increase Q-value. No search over the action space is needed.

Two features make this actor-critic setup stable enough to train:

- **Replay buffer** — transitions are stored and sampled randomly to break temporal correlations, identical to DQN.
- **Soft target network updates** — instead of periodically copying weights wholesale ("hard update"), DDPG nudges the target networks toward the regular networks by a tiny fraction $\tau$ at every step, producing smoother, more stable training targets.

> **⚠️ Note on stability:** DDPG is sensitive to hyperparameters and prone to overestimating Q-values. **TD3** (Twin Delayed DDPG, 2018) addresses these issues by adding twin critics, delayed policy updates, and target action smoothing. If DDPG proves unstable on a task, TD3 or SAC are natural next steps.

## Algorithm Overview

DDPG maintains four networks:

| Network | Role |
|---|---|
| Actor (local) | Actively trained; maps state → continuous action |
| Actor (target) | Stable copy; used to compute next-step actions for Q-targets |
| Critic (local) | Actively trained; maps (state, action) → Q-value |
| Critic (target) | Stable copy; used to compute next-step Q-values for targets |

Each training step:
1. Sample a random mini-batch of transitions $(s, a, r, s', \text{done})$ from the replay buffer.
2. **Update the critic** by minimizing the MSE between predicted Q-values and Bellman targets: $y = r + \gamma \cdot Q_{\phi'}(s', \mu_{\theta'}(s'))$.
3. **Update the actor** by ascending the gradient of the critic's Q-value with respect to the actor's output: $\nabla_\theta J \approx \nabla_a Q_\phi(s, a)\big|_{a=\mu_\theta(s)} \cdot \nabla_\theta \mu_\theta(s)$.
4. **Soft-update both target networks**: $\theta' \leftarrow \tau\,\theta + (1-\tau)\,\theta'$.

During environment interaction, **Ornstein-Uhlenbeck (OU) noise** is added to the actor's output to encourage exploration in continuous action spaces. Noise is disabled at evaluation time.

## Requirements

- Python 3.6+
- `gym` (with `classic_control` extras)
- PyTorch
- NumPy, Matplotlib

## Usage

Open [`DDPG.ipynb`](DDPG.ipynb) and run all cells in order. Training progress (average score over the last 100 episodes) is printed every 100 episodes. After training, actor and critic weights are saved as [`checkpoint_actor.pth`](checkpoint_actor.pth) and [`checkpoint_critic.pth`](checkpoint_critic.pth) and can be reloaded to watch the trained agent.
