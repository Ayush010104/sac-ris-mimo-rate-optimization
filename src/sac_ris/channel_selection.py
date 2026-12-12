"""Screen random channel realizations, keeping only ones with a non-trivial
achievable-rate upper bound, before spending training budget on them."""

from .environment import Environment


def select_good_channels(
    env: Environment, n_candidates: int = 400, rate_threshold: float = 5.0
) -> list[tuple[int, float]]:
    good = []
    for seed in range(n_candidates):
        env.get_channels(sd=seed)
        rate = env.get_optimal_value()
        if rate > rate_threshold:
            good.append((seed, rate))
    return good
