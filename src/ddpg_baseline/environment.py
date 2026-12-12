"""RIS/MIMO environment variant used for the DDPG baseline.

Differs from `sac_ris.environment.Environment` in ways that matter for
reproducing the baseline exactly, not just cosmetically:
- state includes the effective channel matrix H_tot (scaled by 1e6), so
  `input_dims=124` instead of 92.
- `reset()` always reinitializes from the same fixed seed (3245) rather than
  searching for the best of many random resets.
- `get_optimal_value()` repeats its search loop 10x (only the final pass's
  result is kept) and additionally sets `self.F` as a side effect.
"""

import random

import numpy as np
from numpy import argsort, sort

from sac_ris.actions import normalize_action_after_adding_change


def _water_filling(power: float, gain: np.ndarray, weight: np.ndarray):
    """Classical water-filling power allocation (see `sac_ris.environment` for
    the identical routine used by the SAC environment's upper bound)."""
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


def db_to_linear(x):
    return 10 ** (x / 10)


def calculate_distance(p1, p2):
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)


def complex_threshold(z, threshold=1e-7):
    if abs(z.imag) < threshold:
        return complex(z.real, 0)
    return z


def apply_complex_threshold(matrix, threshold=1e-7):
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            matrix[i, j] = complex_threshold(matrix[i, j], threshold)
    return matrix


class Environment:
    def __init__(self):
        self.input_dims = 124
        self.action_dims = 92

        self.max_steps = 10000
        self.Nt = 4
        self.Nr = 4
        self.Ns = 4
        self.h1 = 10
        self.dr = 620
        self.dp = 2
        self.dx = [600, 630, 660]
        self.M = 10
        self.alpha1 = 3.5
        self.alpha2 = 2.2
        self.alpha3 = 2.8
        self.sigma2 = db_to_linear(-90) * 1e-3
        self.P_tx = db_to_linear(40) * 1e-3
        self.d0 = 1
        self.B0 = db_to_linear(-30)
        self.d_T_R = calculate_distance((0, 0, self.h1), (self.dr, 0, 0))

        self.G = np.zeros((self.Nr, self.Nt), dtype=complex)
        self.H_T = np.zeros((3, self.M, self.Nt), dtype=complex)
        self.H_R = np.zeros((3, self.Nr, self.M), dtype=complex)
        self.Ph = np.zeros((3, self.M, self.M), dtype=complex)
        self.phase_1d = np.zeros(3 * self.M, dtype=complex)
        self.F = np.zeros((self.Nt, self.Ns), dtype=complex)
        self.current_step = 0

        self.get_channels(sd=43594)

    def get_channels(self, sd):
        self.G = self.generate_rayleigh_channel_with_pathloss(self.Nr, self.Nt, self.d_T_R, self.alpha1, seed=sd)
        self.H_T, self.H_R = self.generate_rayleigh_channel_RIS(sd)

    def generate_rayleigh_channel_with_pathloss(self, A, B, d, alpha, seed):
        np.random.seed(seed)
        var = self.B0 * (d) ** (-alpha)
        real_part = np.random.normal(loc=0, scale=np.sqrt(var / 2), size=(A, B))
        imag_part = np.random.normal(loc=0, scale=np.sqrt(var / 2), size=(A, B))
        return real_part + 1j * imag_part

    def generate_rayleigh_channel_RIS(self, seed):
        ch1, ch2 = [], []
        for i in range(3):
            d1 = calculate_distance((0, 0, self.h1), (self.dx[i], self.dp, self.h1))
            d2 = calculate_distance((self.dr, 0, 0), (self.dx[i], self.dp, self.h1))

            H1 = self.generate_rayleigh_channel_with_pathloss(self.M, self.Nt, d1, self.alpha2, seed=seed)
            H2 = self.generate_rayleigh_channel_with_pathloss(self.Nr, self.M, d2, self.alpha3, seed=seed)

            ch1.append(H1)
            ch2.append(H2)

        return ch1, ch2

    def initialize_phase_shift_matrix(self, seed):
        np.random.seed(seed)
        Ph, phase_1d = [], []

        for _ in range(3):
            angles = np.random.uniform(0, 2 * np.pi, size=self.M)
            phase_shifts = np.exp(1j * angles)
            Ph.append(np.diag(phase_shifts))
            phase_1d.extend(phase_shifts)

        return Ph, np.array(phase_1d)

    def calculate_H_effective(self):
        H_tot = np.zeros((self.Nr, self.Nt), dtype=complex)
        for i in range(3):
            H_tot += np.matmul(self.H_R[i], np.matmul(self.Ph[i], self.H_T[i]))
        H_tot += self.G
        return H_tot

    def generate_precoding_matrix_rayleigh(self, seed):
        np.random.seed(seed)
        F_real = np.random.uniform(-1, 1, (self.Nt, self.Ns))
        F_imag = np.random.uniform(-1, 1, (self.Nt, self.Ns))
        F = F_real + 1j * F_imag

        norm_squared = np.linalg.norm(F, "fro") ** 2
        return F * np.sqrt(self.P_tx / norm_squared)

    def get_optimal_value(self) -> float:
        """Upper-bound achievable rate. Matches the original baseline's
        10x-repeated search (only the last pass's result survives) and its
        side effect of also setting `self.F` from the SVD precoder."""
        prev_rate = 0.0
        V_tot_final = PP_final = None
        for _ in range(10):
            prev_rate = 0.0
            for _ in range(1000):
                Ph, _ = self.initialize_phase_shift_matrix(seed=random.randint(0, 1000000))
                H_tot = self.calculate_H_effective()
                _, S_tot, V_tot = np.linalg.svd(H_tot)

                weight = np.ones(4)
                gain = (S_tot ** 2) / self.sigma2
                _, _, _, power_alloc, _ = _water_filling(self.P_tx, gain, weight)

                S_sq = np.square(S_tot)
                curr_rate = sum(
                    np.log2(1 + (power_alloc[i] * S_sq[i]) / self.sigma2) for i in range(4)
                )

                if curr_rate > prev_rate:
                    V_tot_final, PP_final = V_tot, power_alloc
                    self.Ph = Ph
                    prev_rate = curr_rate

        self.F = np.matmul(V_tot_final, np.sqrt(np.diag(PP_final)))
        return prev_rate

    def calculate_reward(self):
        H_tot = self.calculate_H_effective()
        mat = np.matmul(H_tot, np.matmul(self.F, np.matmul(self.F.conj().T, H_tot.conj().T)))
        mat /= self.sigma2
        mat += np.identity(self.Nr)
        mat = apply_complex_threshold(mat)
        return np.log2(np.linalg.det(mat).real)

    def _state_vector(self):
        H_tot = self.calculate_H_effective() * 1e6
        parts = [H_tot, self.F] + [self.phase_1d[i * self.M : (i + 1) * self.M] for i in range(3)]
        return np.hstack([np.hstack([np.real(h).flatten(), np.imag(h).flatten()]) for h in parts])

    def reset(self):
        self.current_step = 0
        self.Ph, self.phase_1d = self.initialize_phase_shift_matrix(seed=3245)
        self.F = self.generate_precoding_matrix_rayleigh(seed=3245)

        state_vector = self._state_vector()
        rate_init = self.calculate_reward()

        return state_vector, rate_init

    def step(self, action, prev_r):
        self.current_step += 1
        done = self.current_step >= self.max_steps

        self.Ph += action[1]
        self.F += action[2]
        self.phase_1d += action[0]

        self.phase_1d, self.Ph, self.F = normalize_action_after_adding_change(
            [self.phase_1d, self.Ph, self.F], self.M
        )

        new_r = self.calculate_reward()
        next_state_vector = self._state_vector()
        reward = (new_r - prev_r) * 1000

        return next_state_vector, reward, new_r, done, {}
