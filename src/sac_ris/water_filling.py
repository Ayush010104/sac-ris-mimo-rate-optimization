"""Classical water-filling power allocation, used as the optimization
subroutine inside the channel-capacity upper bound and as a baseline."""

import numpy as np
from numpy import argsort, sort


def GWF(power: float, gain: np.ndarray, weight: np.ndarray):
    """Generalized water-filling power allocation.

    Args:
        power: total power budget.
        gain: per-channel gain (e.g. squared singular values / noise power).
        weight: per-channel weight.

    Returns:
        water_level, index, value, power_alloc, height
    """
    a = sort(gain)[::-1]
    height = sort(1 / (weight * a))
    ind = argsort(1 / (weight * a))
    weight = weight[ind]

    channel = len(a) - 1
    index = channel
    is_done = False

    while not is_done:
        p_test = 0.0
        for i in range(channel):
            p_test += (height[channel] - height[i]) * weight[i]
        if (power - p_test) >= 0:
            index = channel
            break
        channel -= 1

    value = power - p_test
    water_level = value / np.sum(weight[: index + 1]) + height[index]
    power_alloc = (water_level - height) * weight
    power_alloc[power_alloc < 0] = 0

    return water_level, index, value, power_alloc, height
