# Understanding the DDPG Implementation

This document explains how `ddpg_agent.py` and `model.py` implement Deep Deterministic Policy Gradient, tracing the math through the code step by step.

---

## 1. The Objective

DDPG is an **off-policy actor-critic algorithm** for continuous action spaces. It maintains two learned functions:

- A **deterministic policy** (actor): $\mu_\theta(s)$ — maps a state directly to a continuous action.
- An **action-value function** (critic): $Q_\phi(s, a)$ — estimates the expected return of taking action $a$ in state $s$ then following $\mu$.

The actor is trained to maximize the critic's Q-value:

$$J(\theta) = \mathbb{E}_{s \sim \mathcal{D}}\left[ Q_\phi(s,\, \mu_\theta(s)) \right]$$

The critic is trained to satisfy the Bellman equation using transitions sampled from a replay buffer:

$$y = r + \gamma \cdot Q_{\phi'}(s',\, \mu_{\theta'}(s'))$$

$$\mathcal{L}(\phi) = \mathbb{E}\left[(Q_\phi(s, a) - y)^2\right]$$

where $\phi'$ and $\theta'$ are the **target** critic and actor weights respectively — stable, slowly-updated copies used to compute the regression targets without the "moving target" instability that arises when both sides of the Bellman update shift simultaneously.

---

## 2. Network Architecture (`model.py`)

### Actor

The actor is a fully connected network that maps a state vector to a **single deterministic action**.

```
state (3,)  →  FC(400, ReLU)  →  FC(300, ReLU)  →  FC(action_size, tanh)
```

The final `tanh` squashes the output into $[-1, 1]$, matching the Pendulum environment's normalized torque range. The caller in `act()` then clips the noise-augmented action to the same range.

Weight initialization uses $\text{Uniform}(-1/\sqrt{\text{fan\_in}},\ 1/\sqrt{\text{fan\_in}})$ for the first two layers and $\text{Uniform}(-3\times10^{-3},\ 3\times10^{-3})$ for the output layer — a small-range init for the last layer ensures the policy starts near zero, preventing large initial actions from destabilizing early training.

### Critic

The critic maps a `(state, action)` pair to a scalar Q-value:

```
state (3,)   →  FC(400, ReLU)  →  [concatenate action]  →  FC(300, ReLU)  →  FC(1)
action (1,)  ↗
```

The action is injected **after** the first hidden layer rather than at the input. This is standard practice in DDPG: letting the network build a state representation first before mixing in the action tends to improve stability.

---

## 3. The Four Networks (`ddpg_agent.py`, `Agent.__init__`)

```python
self.actor_local  = Actor(state_size, action_size, random_seed).to(device)
self.actor_target = Actor(state_size, action_size, random_seed).to(device)
self.critic_local  = Critic(state_size, action_size, random_seed).to(device)
self.critic_target = Critic(state_size, action_size, random_seed).to(device)
```

DDPG maintains **four networks in total**:

| Network | Trained by backprop? | Used for |
|---|---|---|
| `actor_local` ($\mu_\theta$) | Yes — every step | Selecting actions; computing actor loss |
| `actor_target` ($\mu_{\theta'}$) | No — soft-updated only | Computing $\mu_{\theta'}(s')$ for Q-targets |
| `critic_local` ($Q_\phi$) | Yes — every step | Computing Q-values; computing actor loss |
| `critic_target` ($Q_{\phi'}$) | No — soft-updated only | Computing $Q_{\phi'}(s', a')$ for Q-targets |

Both optimizers use the local networks. The target networks never receive gradients; they are updated exclusively through the `soft_update` mechanism described in section 7.

---

## 4. Exploration: Ornstein-Uhlenbeck Noise (`OUNoise`)

DDPG's actor is **deterministic** — $\mu_\theta(s)$ always outputs the same action for the same state. During training this means it never explores unless noise is explicitly added.

The `OUNoise` class generates temporally correlated noise via the Ornstein-Uhlenbeck process:

$$dx_t = \theta(\mu - x_t)\,dt + \sigma\,dW_t$$

In discrete form:

```python
dx = self.theta * (self.mu - x) + self.sigma * np.array([random.random() for i in range(len(x))])
self.state = x + dx
```

- $\theta = 0.15$ controls how quickly the noise reverts to its mean $\mu = 0$.
- $\sigma = 0.2$ controls the magnitude of random perturbation.

This produces smoother, more physically plausible exploration than i.i.d. Gaussian noise — useful in continuous control where jerky random actions can send the environment into bad states. In `act()`, this noise is added to the actor's output and the result is clipped to $[-1, 1]$:

```python
action += self.noise.sample()
return np.clip(action, -1, 1)
```

`add_noise=False` is passed at evaluation time to get the pure deterministic policy.

---

## 5. Replay Buffer (`ReplayBuffer`)

```python
self.memory = deque(maxlen=BUFFER_SIZE)  # BUFFER_SIZE = 1e5
```

Every transition $(s, a, r, s', \text{done})$ is stored as a named tuple and added to a fixed-capacity deque. When the buffer is full, the oldest transitions are automatically discarded.

```python
def add(self, state, action, reward, next_state, done):
    e = self.experience(state, action, reward, next_state, done)
    self.memory.append(e)
```

`sample()` draws `BATCH_SIZE = 128` transitions uniformly at random and converts them to stacked PyTorch tensors:

```python
experiences = random.sample(self.memory, k=self.batch_size)
states = torch.from_numpy(np.vstack([e.state for e in experiences ...])).float().to(device)
```

Random sampling breaks the **temporal correlation** between consecutive transitions. Without it, the mini-batches would be highly correlated (consecutive states in a trajectory are nearly identical), causing the gradient updates to overfit to the current slice of experience and destabilize training — the same motivation as in DQN.

Learning is triggered in `step()` only once the buffer holds at least one full batch:

```python
if len(self.memory) > BATCH_SIZE:
    experiences = self.memory.sample()
    self.learn(experiences, GAMMA)
```

---

## 6. The Learning Step (`learn`)

### 6a. Critic Update

```python
actions_next = self.actor_target(next_states)
Q_targets_next = self.critic_target(next_states, actions_next)
Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))
```

This computes the Bellman target $y_i$:

$$y_i = r_i + \gamma \cdot Q_{\phi'}(s'_i,\, \mu_{\theta'}(s'_i)) \cdot (1 - \text{done}_i)$$

Multiplying by $(1 - \text{done}_i)$ zeros out the bootstrap term for terminal transitions — there is no future reward after the episode ends.

Both $\mu_{\theta'}$ (`actor_target`) and $Q_{\phi'}$ (`critic_target`) are used here, not the local networks. This is intentional: the targets are computed from the **stable, slowly-moving** target networks so that the regression target $y_i$ doesn't shift every step alongside $\phi$.

```python
Q_expected = self.critic_local(states, actions)
critic_loss = F.mse_loss(Q_expected, Q_targets)
self.critic_optimizer.zero_grad()
critic_loss.backward()
self.critic_optimizer.step()
```

The local critic $Q_\phi$ is trained to minimize the squared error against $y_i$.

### 6b. Actor Update

```python
actions_pred = self.actor_local(states)
actor_loss = -self.critic_local(states, actions_pred).mean()
self.actor_optimizer.zero_grad()
actor_loss.backward()
self.actor_optimizer.step()
```

This implements the **deterministic policy gradient**:

$$\nabla_\theta J(\theta) \approx \frac{1}{N} \sum_i \nabla_a Q_\phi(s_i, a)\big|_{a=\mu_\theta(s_i)} \cdot \nabla_\theta \mu_\theta(s_i)$$

In PyTorch, this gradient flows automatically: `actor_local(states)` produces actions, those actions are fed into `critic_local`, and `backward()` traces through both networks. The negative sign converts the maximization of Q into a minimization loss.

Notice the actor update uses `critic_local` (not `critic_target`). This is correct — we want the gradient of the **most current** Q-function with respect to the actor's parameters. The target networks are only used for the Bellman regression targets.

---

## 7. Soft Target Updates (`soft_update`)

```python
def soft_update(self, local_model, target_model, tau):
    for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
        target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)
```

This implements the soft update rule:

$$\theta' \leftarrow \tau\,\theta + (1-\tau)\,\theta'$$

with `TAU = 1e-3`, meaning at each step:

- The target network becomes **99.9% its previous self** and only **0.1% of the local network**.

This contrasts with DQN's "hard update" — copying weights wholesale every $N$ steps. Soft updates let the target track the local network **continuously** but slowly, so training targets shift smoothly rather than jumping. In practice this tends to produce more stable convergence.

Both target networks are updated at the end of every `learn()` call:

```python
self.soft_update(self.critic_local, self.critic_target, TAU)
self.soft_update(self.actor_local,  self.actor_target,  TAU)
```

---

## 8. Full Code Mapping

| Math | Code | What it's doing |
|---|---|---|
| $\mu_\theta(s)$ | `Actor.forward` → `F.tanh(self.fc3(x))` | Deterministic policy: maps state → bounded continuous action. |
| $Q_\phi(s, a)$ | `Critic.forward` → `self.fc3(x)` (scalar) | Action-value function: maps (state, action) → expected return. |
| Add exploration noise | `self.noise.sample()` added to `actor_local` output | OU noise gives temporally correlated exploration in continuous action space. |
| Store $(s, a, r, s', d)$ | `self.memory.add(...)` | Saves each transition to the replay buffer. |
| Sample mini-batch | `self.memory.sample()` | Randomly draws 128 uncorrelated transitions. |
| Compute Bellman target $y_i$ | `Q_targets = rewards + gamma * Q_targets_next * (1-dones)` | Uses target actor + target critic to form stable regression targets. |
| Critic loss $\mathcal{L}(\phi)$ | `F.mse_loss(Q_expected, Q_targets)` | Trains critic to predict Q-values consistent with the Bellman equation. |
| Actor loss $-J(\theta)$ | `-self.critic_local(states, actions_pred).mean()` | Trains actor to output actions that maximize the critic's Q-value. |
| Backprop critic | `critic_loss.backward()` + `critic_optimizer.step()` | Gradient descent on $\mathcal{L}(\phi)$. |
| Backprop actor | `actor_loss.backward()` + `actor_optimizer.step()` | Gradient ascent on $J(\theta)$ via the deterministic policy gradient. |
| Soft update $\theta' \leftarrow \tau\theta + (1-\tau)\theta'$ | `self.soft_update(local, target, TAU)` | Slowly blends local weights into target weights every step. |

---

## 9. Important Design Choices

**Why does the critic take action as a mid-layer input rather than at the input?**
Injecting the action after the first hidden layer (`fcs1`) lets the network build a useful state representation before combining it with the action. This design comes directly from the original DDPG paper and has been found to improve stability empirically.

**Why clip the action to $[-1, 1]$ after adding noise?**
The actor's `tanh` output is already in $[-1, 1]$, but OU noise can push the sum outside that range. Clipping ensures the action remains valid for the environment's action space. Without this, the environment might reject or saturate the action.

**Why use the target actor (not the local actor) when computing Q-targets for the critic update?**
If the critic update used `actor_local` to generate next-state actions, then the same network being updated would also be shifting the targets — a feedback loop that tends to diverge. Using the slowly-changing `actor_target` breaks this loop.

**Why is `WEIGHT_DECAY = 0` for the critic optimizer?**
L2 weight decay on the critic can interfere with learning accurate Q-values in continuous control. The original DDPG paper experimented with small weight decay values; setting it to zero here simplifies tuning.

**What does `(1 - dones)` do in the Bellman target?**
It masks out the bootstrap term for terminal transitions. At the end of an episode, there is no $s'$ to estimate future reward from, so the target is simply $y_i = r_i$ — the immediate reward alone.
