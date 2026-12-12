"""Train the DDPG baseline, used for comparison against the paper's SAC agent.

Usage:
    python scripts/train_ddpg.py --n-channels 250 --n-episodes 10 --max-steps 300

Note: the original baseline run set `total_episodes=30` but its training
loop actually iterated `range(10)` episodes per channel; this script's
`--n-episodes` default (10) matches what was actually run.
"""

import argparse
import os
import sys

import numpy as np
from tensorflow import keras

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ddpg_baseline.agent import build_ddpg_agent, policy, update_target
from ddpg_baseline.environment import Environment
from sac_ris.actions import unflatten_action


def parse_args():
    parser = argparse.ArgumentParser(description="Train the DDPG baseline on the RIS-aided MIMO rate-optimization MDP.")
    parser.add_argument("--n-candidates", type=int, default=400)
    parser.add_argument("--rate-threshold", type=float, default=5.0)
    parser.add_argument("--n-channels", type=int, default=250)
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--tau", type=float, default=0.0001)
    parser.add_argument("--initial-sigma", type=float, default=0.6)
    parser.add_argument("--min-sigma", type=float, default=0.3)
    parser.add_argument("--decay-rate", type=float, default=0.9995)
    parser.add_argument("--output-dir", default="artifacts")
    return parser.parse_args()


def select_good_channels(env, n_candidates, rate_threshold):
    good = []
    for seed in range(n_candidates):
        env.get_channels(sd=seed)
        rate = env.get_optimal_value()
        if rate > rate_threshold:
            good.append((seed, rate))
    return good


def main():
    args = parse_args()

    env = Environment()
    env.max_steps = args.max_steps

    print(f"[INFO] Screening {args.n_candidates} channel seeds (rate > {args.rate_threshold})...")
    sd_arr = select_good_channels(env, args.n_candidates, args.rate_threshold)
    sd_arr = sd_arr[: args.n_channels]
    print(f"[INFO] Training on {len(sd_arr)} channels.")

    avg_of_moving_average = [[0.0] * args.n_episodes for _ in sd_arr]
    max_per_ep_per_ch = [[0.0] * args.n_episodes for _ in sd_arr]

    for ch, (seed, _) in enumerate(sd_arr):
        buffer, noise, actor_model, critic_model, target_actor, target_critic = build_ddpg_agent(
            num_states=env.input_dims, num_actions=env.action_dims, noise_sigma=args.initial_sigma
        )
        env.get_channels(sd=seed)

        ep_reward_list = []
        for ep in range(args.n_episodes):
            running_max = -99
            prev_state, prev_rate = env.reset()
            running_max = max(running_max, prev_rate)
            episodic_reward = 0.0

            done = False
            while not done:
                tf_prev_state = keras.ops.expand_dims(keras.ops.convert_to_tensor(prev_state), 0)

                if ep > 10:
                    noise.sigma = max(noise.sigma * args.decay_rate, args.min_sigma)

                action = policy(tf_prev_state, noise, actor_model, lower_bound=-1, upper_bound=1)
                ac = unflatten_action(action, env)

                state, reward, new_rate, done, _ = env.step(ac, prev_rate)
                prev_rate = new_rate

                buffer.record((prev_state, action, reward, state))
                running_max = max(running_max, prev_rate)
                episodic_reward += reward

                buffer.learn()
                update_target(target_actor, actor_model, args.tau)
                update_target(target_critic, critic_model, args.tau)

                prev_state = state

            ep_reward_list.append(episodic_reward)
            avg_reward = float(np.mean(ep_reward_list[-40:]))

            avg_of_moving_average[ch][ep] = avg_reward
            max_per_ep_per_ch[ch][ep] = running_max
            print(
                f"[Channel {ch}] Episode {ep} | Avg Reward: {avg_reward:.2f} | Max Rate: {running_max:.2f}"
            )

    os.makedirs(args.output_dir, exist_ok=True)
    np.save(os.path.join(args.output_dir, "ddpg_avg_of_moving_average.npy"), np.array(avg_of_moving_average))
    np.save(os.path.join(args.output_dir, "ddpg_max_per_ep_per_ch.npy"), np.array(max_per_ep_per_ch))
    print(f"[INFO] Saved results to {args.output_dir}/")


if __name__ == "__main__":
    main()
