"""DQN and DDPG agents that select the RIS configuration from the channels and the SNR.

Each decision is a one-slot problem, so the discount is 0 and the Q target is the reward.
Target networks would have no effect and are left out.
"""
import time

import numpy as np                                  # before torch (OpenMP runtime order)
import torch
import torch.nn as nn

from system import (CONFIGS, N, P_TX, SNR_DB, TRAINING, VALIDATION, draw_channels, exhaustive,
                    rate_of, rng_stream)

LR, BATCH = 3e-4, 128                               # chosen on validation data
REPLAY, WARMUP, N_ENV = 100_000, 5_000, 32
STEPS_PER_UPDATE, STEPS_PER_VALIDATION = 4, 20_000


def mlp(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                         nn.Linear(256, n_out))


class DQN:
    """Scores each of the 256 configurations. The action is the index of one configuration."""
    name, stream = "DQN", 101

    def __init__(self, n_in):
        self.net = mlp(n_in, len(CONFIGS))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=LR)
        self.actions = torch.zeros(REPLAY, dtype=torch.int64)

    @torch.no_grad()
    def act(self, s):
        return self.net(s).argmax(1).numpy()

    def explore(self, s, rng, t, steps):
        """Epsilon falls linearly from 1 to 0.05 over the first half of the training."""
        if t < WARMUP:
            return rng.integers(0, len(CONFIGS), len(s))
        a = self.act(s)
        random = rng.random(len(s)) < max(0.05, 1 - 0.95 * t / (0.5 * steps))
        a[random] = rng.integers(0, len(CONFIGS), random.sum())
        return a

    def configuration(self, a):
        return CONFIGS[a]

    def update(self, s, a, r):
        q = self.net(s).gather(1, a[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(q, r)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.opt.step()


class DDPG:
    """The actor outputs N continuous phases. The RIS executes the nearest 2-bit phases."""
    name, stream, noise = "DDPG", 103, 0.3

    def __init__(self, n_in):
        self.net = nn.Sequential(mlp(n_in, N), nn.Tanh())                   # actor, phases / pi
        self.critic = mlp(n_in + 2 * N, 1)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=LR)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=LR)
        self.actions = torch.zeros(REPLAY, N)

    @torch.no_grad()
    def act(self, s):
        return (np.pi * self.net(s)).numpy()

    def explore(self, s, rng, t, steps):
        if t < WARMUP:
            theta = rng.uniform(-np.pi, np.pi, (len(s), N))
        else:
            theta = self.act(s) + self.noise * rng.standard_normal((len(s), N))
        return np.mod(theta + np.pi, 2 * np.pi) - np.pi

    def configuration(self, theta):
        """Nearest-phase map onto {0, pi/2, pi, 3pi/2}."""
        return np.rint(theta / (np.pi / 2)).astype(int) % 4

    def q(self, s, theta):
        return self.critic(torch.cat([s, torch.cos(theta), torch.sin(theta)], 1)).squeeze(1)

    def update(self, s, theta, r):
        critic_loss = nn.functional.mse_loss(self.q(s, theta), r)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        actor_loss = -self.q(s, np.pi * self.net(s)).mean()
        self.opt.zero_grad()
        actor_loss.backward()
        self.opt.step()


AGENTS = {"dqn": DQN, "ddpg": DDPG}


# ---------------- state, reward scale and saved models ----------------
def channel_features(ch):
    """Real and imaginary parts of the cascaded channel of each element and of the direct link."""
    H_br, h_ru, h_d = ch
    n = len(H_br)
    cascade = (h_ru.conj()[:, :, :, None] * H_br[:, None]).reshape(n, -1)
    direct = h_d.reshape(n, -1)
    return np.concatenate([cascade.real, cascade.imag, direct.real, direct.imag], 1)


def state(ch, i, scale):
    """Scaled features and normalized SNR. i is the SNR index, one for all draws or one per draw."""
    snr = np.broadcast_to(SNR_DB[i] / 30, len(ch[0]))[:, None]
    return torch.from_numpy(np.hstack([channel_features(ch) / scale, snr]).astype(np.float32))


def scales():
    """Standard deviation of each feature, and mean random-phase sum rate at each SNR."""
    feats, reward = [], []
    for i in range(len(SNR_DB)):
        rng = rng_stream(TRAINING, 999, i)
        ch = draw_channels(rng, 500)
        feats.append(channel_features(ch))
        reward.append(rate_of(ch, rng.integers(0, 4, (500, N)), P_TX[i]).mean())
    return np.concatenate(feats).std(0), np.array(reward)


def save(path, agent, scale):
    torch.save({"agent": agent.name.lower(), "weights": agent.net.state_dict(),
                "scale": torch.from_numpy(scale)}, path)


def load(path):
    model = torch.load(path)
    agent = AGENTS[model["agent"]](len(model["scale"]) + 1)
    agent.net.load_state_dict(model["weights"])
    return agent, model["scale"].numpy()


# ---------------- training ----------------
def train(kind, path, steps=1_000_000, seed=0):
    """Train one agent for all SNR values and save the checkpoint with the best validation score."""
    torch.set_num_threads(1)
    scale, reward_scale = scales()
    val = [draw_channels(rng_stream(VALIDATION, i), 200) for i in range(len(SNR_DB))]
    val_state = [state(ch, i, scale) for i, ch in enumerate(val)]
    val_bound = [exhaustive(ch, P_TX[i]).mean() for i, ch in enumerate(val)]

    env_rng = rng_stream(TRAINING, seed)
    rng = rng_stream(TRAINING, seed, AGENTS[kind].stream, 2)
    torch.manual_seed(int(rng.integers(2 ** 31)))
    agent = AGENTS[kind](len(scale) + 1)
    S, R = torch.zeros(REPLAY, len(scale) + 1), torch.zeros(REPLAY)

    best, start = -np.inf, time.time()
    for t in range(0, steps, N_ENV):
        i = env_rng.integers(0, len(SNR_DB), N_ENV)
        ch = draw_channels(env_rng, N_ENV)
        s = state(ch, i, scale)
        a = agent.explore(s, rng, t, steps)

        # The reward is the sum rate of the configuration that the RIS executes, scaled per SNR.
        r = rate_of(ch, agent.configuration(a), P_TX[i]) / reward_scale[i]
        j = (t + np.arange(N_ENV)) % REPLAY
        S[j], R[j] = s, torch.from_numpy(r.astype(np.float32))
        agent.actions[j] = torch.from_numpy(a).to(agent.actions.dtype)

        done = t + N_ENV
        if done >= WARMUP:
            for _ in range(N_ENV // STEPS_PER_UPDATE):
                b = rng.integers(0, min(done, REPLAY), BATCH)
                agent.update(S[b], agent.actions[b], R[b])

        if done // STEPS_PER_VALIDATION > t // STEPS_PER_VALIDATION or done >= steps:
            score = np.mean([rate_of(val[i], agent.configuration(agent.act(val_state[i])), P_TX[i]).mean()
                             / val_bound[i] for i in range(len(SNR_DB))])
            print(f"step {done:8d}  validation score {score:.4f}  {time.time() - start:6.0f} s", flush=True)
            if score > best:
                best = score
                save(path, agent, scale)
