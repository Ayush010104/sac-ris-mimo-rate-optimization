"""Helpers for the incremental action representation.

The agent's action is a flat real vector. It is unflattened into a
per-RIS phase-shift update and a precoding-matrix update, added onto the
current state (not replacing it), then renormalized to satisfy the
unit-modulus phase-shift constraint and the transmit-power budget.
"""

import numpy as np


def unflatten_action(action: np.ndarray, env) -> list:
    """Split a flat action vector into [phase_1d, per-RIS phase matrices, precoding matrix]."""
    phase_shift_length = 6 * env.M
    ph_action = []
    ph_action_1d = []

    for i in range(3):
        ph = (
            action[env.M * (2 * i) : env.M * (2 * i + 1)]
            + 1j * action[env.M * (2 * i + 1) : env.M * (2 * i + 2)]
        )
        ph_action_1d.extend(ph)
        ph_action.append(np.diag(ph))

    f_action_real = action[phase_shift_length : phase_shift_length + env.Nt * env.Ns].reshape(
        env.Nt, env.Ns
    )
    f_action_imag = action[phase_shift_length + env.Nt * env.Ns :].reshape(env.Nt, env.Ns)
    f_action = f_action_real + 1j * f_action_imag

    return [np.array(ph_action_1d), ph_action, f_action]


def normalize_action_after_adding_change(ac: list, m: int):
    """Renormalize phase shifts to unit modulus and precoding power to sqrt(10)."""
    arr = ac[0]
    for i in range(len(arr)):
        comp = arr[i]
        mod_val = np.sqrt(comp.real ** 2 + comp.imag ** 2)
        arr[i] = comp / mod_val

    arr_diag = [np.diag(arr[i * m : (i + 1) * m]) for i in range(3)]

    pre_mat = ac[2]
    fro_norm = np.linalg.norm(pre_mat, "fro")
    pre_mat = pre_mat * (np.sqrt(10) / fro_norm)

    return arr, arr_diag, pre_mat


def whiten(state: np.ndarray) -> np.ndarray:
    return (state - np.mean(state)) / np.std(state)
