"""State whitening and the DDPG actor/critic network builders."""

import numpy as np
import keras
from keras import layers


class StateWhitening:
    def __init__(self, state_dim: int):
        self.mean = np.zeros(state_dim)
        self.cov_inv_sqrt = np.eye(state_dim)
        self.epsilon = 1e-6

    def fit(self, states: np.ndarray):
        self.mean = np.mean(states, axis=0)
        cov_matrix = np.cov(states, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov_matrix + self.epsilon * np.eye(len(cov_matrix)))
        self.cov_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

    def transform(self, states: np.ndarray) -> np.ndarray:
        return (states - self.mean) @ self.cov_inv_sqrt


def get_actor(num_states: int, num_actions: int) -> keras.Model:
    last_init = keras.initializers.RandomUniform(minval=-0.1, maxval=0.1)

    inputs = layers.Input(shape=(num_states,))

    out = layers.Dense(512)(inputs)
    out = layers.LeakyReLU(negative_slope=0.01)(out)
    out = layers.BatchNormalization()(out)

    out = layers.Dense(512)(out)
    out = layers.LeakyReLU(negative_slope=0.01)(out)
    out = layers.BatchNormalization()(out)

    out = layers.Dense(256)(out)
    out = layers.LeakyReLU(negative_slope=0.01)(out)

    outputs = layers.Dense(num_actions, kernel_initializer=last_init)(out)
    normalized_outputs = layers.LayerNormalization()(outputs)

    return keras.Model(inputs, normalized_outputs)


def get_critic(num_states: int, num_actions: int, whitening: StateWhitening) -> keras.Model:
    last_init = keras.initializers.RandomUniform(minval=-0.01, maxval=0.01)

    state_input = layers.Input(shape=(num_states,))
    whitened_state = layers.Lambda(lambda x: (x - whitening.mean) @ whitening.cov_inv_sqrt)(state_input)

    state_out = layers.Dense(256)(whitened_state)
    state_out = layers.LeakyReLU(negative_slope=0.01)(state_out)
    state_out = layers.BatchNormalization()(state_out)

    state_out = layers.Dense(256)(state_out)
    state_out = layers.LeakyReLU(negative_slope=0.01)(state_out)
    state_out = layers.BatchNormalization()(state_out)

    action_input = layers.Input(shape=(num_actions,))
    action_out = layers.Dense(256)(action_input)
    action_out = layers.LeakyReLU(negative_slope=0.01)(action_out)

    concat = layers.Concatenate()([state_out, action_out])

    out = layers.Dense(256)(concat)
    out = layers.LeakyReLU(negative_slope=0.01)(out)
    out = layers.Dense(256)(out)
    out = layers.LeakyReLU(negative_slope=0.01)(out)

    outputs = layers.Dense(1, kernel_initializer=last_init)(out)

    return keras.Model([state_input, action_input], outputs)
