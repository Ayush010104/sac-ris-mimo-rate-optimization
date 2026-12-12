# Rate Optimization in a Distributed RIS-Aided MIMO System Using Soft Actor-Critic

Published at **IEEE VTC2025-Fall**: [ieeexplore.ieee.org/document/11310634](https://ieeexplore.ieee.org/document/11310634)
Project page: [ayush010104.github.io/sac-ris-mimo-rate-optimization](https://ayush010104.github.io/sac-ris-mimo-rate-optimization/)

**Authors:** Ayush B. Patel, Abhishek Jindal — DAIICT

## Overview

Precoding at the transmitter and phase shifts across multiple reconfigurable
intelligent surfaces (RISs) must be jointly optimized to maximize the
achievable rate — a non-convex, NP-hard problem. This repo contains the
Markov decision process formulation and Soft Actor-Critic (SAC) agent used
to solve it, plus the DDPG baseline it's compared against.

Two design choices drive the SAC result:

- **Incremental action space.** The agent outputs a *delta* added onto the
  current phase-shift and precoding matrices (renormalized afterward) rather
  than an absolute value — see `step()` in [`src/sac_ris/environment.py`](src/sac_ris/environment.py).
- **Fixed-start episodes.** Each episode restarts from the *same* (best-found)
  initial state rather than a random one, turning the optimization into
  something closer to a game the agent learns to win consistently — see
  `scripts/train.py`.

Averaged across 250 independent channel realizations, this improves the
achievable rate by **8% over classical alternating optimization** and
**4.53% over DDPG**, and by **15.5% over the alternative (non-incremental)
action formulation**.

## Repository structure

```
src/sac_ris/            SAC method (the paper's main result)
  environment.py          RIS/MIMO channel simulator + water-filling upper bound
  actions.py               Incremental-action unflatten/renormalize helpers
  buffer.py                 Replay buffer
  networks.py              Actor, twin critics, value network, state whitening
  agent.py                  SAC agent (stochastic policy, twin-Q, auto temperature)
  channel_selection.py     Screens channel seeds by their rate upper bound

src/ddpg_baseline/       DDPG baseline (comparison point only)
  environment.py           RIS/MIMO variant used for this baseline (see note below)
  noise.py                  Gaussian exploration noise
  networks.py              Actor/critic network builders
  agent.py                  Replay buffer, target updates, agent factory

scripts/
  train.py                 SAC training loop: fresh agent per channel, N episodes each
  train_ddpg.py             DDPG baseline training loop
  plot_results.py           Rate-trace / learning-curve plotting

docs/                    GitHub Pages project page (served from /docs)
```

There are no notebooks in this repo — everything is organized as importable
modules with a CLI entry point per method, rather than notebook cells relying
on shared globals.

## Running it

```bash
pip install -r requirements.txt

# SAC (the paper's method)
python scripts/train.py --n-channels 250 --n-episodes 30 --max-steps 300
python scripts/plot_results.py --results artifacts/training_data.pkl

# DDPG baseline
python scripts/train_ddpg.py --n-channels 250 --n-episodes 10 --max-steps 300
```

Defaults match the paper's setup: 4x4 MIMO (`Nt=Nr=Ns=4`), 3 RIS surfaces
with 10 elements each, channel realizations screened for an achievable-rate
upper bound above 5 bps/Hz before training.

## Note on the DDPG baseline

`src/ddpg_baseline/environment.py` is a genuinely different environment from
`src/sac_ris/environment.py`, not just a reformatted copy — differences that
matter for reproducing the comparison:

- Its state additionally includes the effective channel matrix `H_tot`
  (scaled by `1e6`), so `input_dims=124` instead of SAC's 92.
- `reset()` always reinitializes from one fixed seed rather than searching
  for the best of many random resets.
- Its `get_optimal_value()` upper-bound search repeats its inner search loop
  10x (keeping only the last pass) and, unlike the SAC environment's version,
  this also sets `self.F` as a side effect — both preserved here exactly
  since this baseline's published numbers came from that code path.

The original run behind this baseline (`total_episodes=30` was configured but
only 10 episodes per channel were actually executed) completed just one
episode of one channel before being interrupted; `scripts/train_ddpg.py` is a
clean, runnable reconstruction of that same method, not a replay of that
specific incomplete run.
