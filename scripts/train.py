"""Train the SAC agent, restarting from a fresh agent + the best-of-many
initial state for each selected channel realization.

Usage:
    python scripts/train.py --n-channels 250 --n-episodes 30 --max-steps 300
"""

import argparse
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sac_ris.actions import unflatten_action
from sac_ris.agent import Agent
from sac_ris.channel_selection import select_good_channels
from sac_ris.environment import Environment


def parse_args():
    parser = argparse.ArgumentParser(description="Train SAC on the RIS-aided MIMO rate-optimization MDP.")
    parser.add_argument("--n-candidates", type=int, default=400, help="channel seeds to screen")
    parser.add_argument("--rate-threshold", type=float, default=5.0, help="min upper-bound rate to keep a channel")
    parser.add_argument("--n-channels", type=int, default=250, help="channels actually trained on")
    parser.add_argument("--n-episodes", type=int, default=30, help="episodes per channel")
    parser.add_argument("--max-steps", type=int, default=300, help="steps per episode")
    parser.add_argument("--init-restarts", type=int, default=10000, help="resets tried to pick the best starting state")
    parser.add_argument("--output-dir", default="artifacts", help="where to save results")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.autograd.set_detect_anomaly(True)

    env = Environment()
    env.max_steps = args.max_steps

    print(f"[INFO] Screening {args.n_candidates} channel seeds (rate > {args.rate_threshold})...")
    sd_arr = select_good_channels(env, args.n_candidates, args.rate_threshold)
    sd_arr = sd_arr[: args.n_channels]
    print(f"[INFO] Training on {len(sd_arr)} channels.")

    n_episodes = args.n_episodes
    best_score = 0.0
    avg_of_moving_average = [[0.0] * n_episodes for _ in sd_arr]
    max_per_ep_per_ch = [[0.0] * n_episodes for _ in sd_arr]
    rate_trace = []

    for ch, (seed, _) in enumerate(sd_arr):
        agent = Agent(input_dims=92, env=env, n_actions=env.action_dims)
        env.get_channels(sd=seed)

        best_init_rate = float("-inf")
        starting_state = starting_rate = starting_phase_1d = starting_Ph = starting_precoding = None
        for _ in range(args.init_restarts):
            s, r, p1d, Ph, prec = env.reset()
            if r > best_init_rate:
                best_init_rate = r
                starting_state, starting_rate = s, r
                starting_phase_1d, starting_Ph, starting_precoding = p1d, Ph, prec

        print(f"[INFO] Channel {ch} (seed {seed}): best initial rate {starting_rate:.4f}")

        score_history = []
        for ep in range(n_episodes):
            env.current_step = 0
            observation = starting_state
            prev_rate = starting_rate
            env.phase_1d = starting_phase_1d
            env.Ph = starting_Ph
            env.F = starting_precoding
            running_max = max(-99, prev_rate)
            done = False
            score = 0.0

            while not done:
                rate_trace.append(prev_rate)

                action = agent.choose_action(observation)

                obs_t = torch.tensor(observation[:92], dtype=torch.float32, requires_grad=True)
                env.tensor_reward(obs_t).backward()
                grad_numpy = obs_t.grad.detach().numpy().copy()

                ac = unflatten_action(action, env)
                observation_, reward, new_rate, done, _ = env.step(ac, prev_rate, grad_numpy)
                prev_rate = new_rate
                running_max = max(running_max, prev_rate)

                score += reward
                agent.remember(observation, action, reward, observation_, done)
                agent.learn()

                observation = observation_

            score_history.append(score)
            avg_score = float(np.mean(score_history[-40:]))
            best_score = max(best_score, avg_score)

            avg_of_moving_average[ch][ep] = avg_score
            max_per_ep_per_ch[ch][ep] = running_max
            print(
                f"[Channel {ch}] Episode {ep} | Score: {score:.2f} | "
                f"Avg Score: {avg_score:.2f} | Max Rate: {running_max:.2f}"
            )

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "training_data.pkl"), "wb") as f:
        pickle.dump(
            {
                "avg_of_moving_average": avg_of_moving_average,
                "max_per_ep_per_ch": max_per_ep_per_ch,
                "rate": rate_trace,
            },
            f,
        )
    print(f"[INFO] Saved results to {args.output_dir}/training_data.pkl")


if __name__ == "__main__":
    main()
