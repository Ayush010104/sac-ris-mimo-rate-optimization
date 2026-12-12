# Rate Optimization in a Distributed RIS-Aided MIMO System Using Soft Actor-Critic

Published at **IEEE VTC2025-Fall**: [ieeexplore.ieee.org/document/11310634](https://ieeexplore.ieee.org/document/11310634)
Project page: [ayush010104.github.io/sac-ris-mimo-rate-optimization](https://ayush010104.github.io/sac-ris-mimo-rate-optimization/)

**Authors:** Ayush B. Patel, Abhishek Jindal — DAIICT

## Overview

Precoding at the transmitter and phase shifts across multiple reconfigurable
intelligent surfaces (RISs) must be jointly optimized to maximize the
achievable rate — a non-convex, NP-hard problem. This repo contains the
Markov decision process formulation and Soft Actor-Critic (SAC) agent used
to solve it.

Two design choices drive the result:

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
src/sac_ris/
  environment.py       RIS/MIMO channel simulator (the MDP's env)
  water_filling.py      Classical water-filling power allocation (GWF)
  actions.py            Incremental-action unflatten/renormalize helpers
  buffer.py              Replay buffer
  networks.py           Actor, twin critics, value network, state whitening
  agent.py               SAC agent (stochastic policy, twin-Q, auto temperature)
  channel_selection.py  Screens channel seeds by their rate upper bound

scripts/
  train.py              Training loop: fresh agent per channel, N episodes each
  plot_results.py        Rate-trace / learning-curve plotting

notebooks/
  sac_training_original.ipynb   Original Colab notebook that produced the
                                 paper's results, kept for provenance
  ddpg_baseline.ipynb           DDPG baseline used for comparison (see note
                                 below — its saved run is incomplete)

docs/                    GitHub Pages project page (served from /docs)
```

## Running it

```bash
pip install -r requirements.txt
python scripts/train.py --n-channels 250 --n-episodes 30 --max-steps 300
python scripts/plot_results.py --results artifacts/training_data.pkl
```

Defaults match the paper's setup: 4x4 MIMO (`Nt=Nr=Ns=4`), 3 RIS surfaces
with 10 elements each, channel realizations screened for an achievable-rate
upper bound above 5 bps/Hz before training.

## Relationship to the notebooks

The `src/` package is a cleaned, modular extraction of
`sac_training_original.ipynb` — same environment, same agent, same training
loop — reorganized into importable modules instead of notebook cells relying
on shared globals. That notebook also has some exploratory diagnostic plots
(actor/critic loss, entropy-temperature trace) not reproduced in the script
version; see the notebook itself for those.

`ddpg_baseline.ipynb` is the DDPG implementation used for the "4.53% over
DDPG" comparison on the project page. It's included for reference, but its
saved run was interrupted partway through (one episode of one channel) — the
trailing cells that plot/save results reflect an earlier, separate run, not
the execution recorded in that notebook. Treat it as a reference
implementation rather than a reproducible artifact as-is.
