"""DDPG replay buffer + update rule, and the agent factory / action policy."""

import keras
import numpy as np
import tensorflow as tf

from .networks import StateWhitening, get_actor, get_critic
from .noise import GaussianNoise


class Buffer:
    def __init__(
        self,
        actor_model,
        critic_model,
        target_actor,
        target_critic,
        actor_optimizer,
        critic_optimizer,
        gamma: float,
        num_states: int,
        num_actions: int,
        buffer_capacity: int = 100000,
        batch_size: int = 64,
    ):
        self.actor_model = actor_model
        self.critic_model = critic_model
        self.target_actor = target_actor
        self.target_critic = target_critic
        self.actor_optimizer = actor_optimizer
        self.critic_optimizer = critic_optimizer
        self.gamma = gamma

        self.buffer_capacity = buffer_capacity
        self.batch_size = batch_size
        self.buffer_counter = 0

        self.state_buffer = np.zeros((buffer_capacity, num_states))
        self.action_buffer = np.zeros((buffer_capacity, num_actions))
        self.reward_buffer = np.zeros((buffer_capacity, 1))
        self.next_state_buffer = np.zeros((buffer_capacity, num_states))

    def record(self, obs_tuple):
        index = self.buffer_counter % self.buffer_capacity

        self.state_buffer[index] = obs_tuple[0]
        self.action_buffer[index] = obs_tuple[1]
        self.reward_buffer[index] = obs_tuple[2]
        self.next_state_buffer[index] = obs_tuple[3]

        self.buffer_counter += 1

    @tf.function
    def update(self, state_batch, action_batch, reward_batch, next_state_batch):
        with tf.GradientTape() as tape:
            target_actions = self.target_actor(next_state_batch, training=True)
            y = reward_batch + self.gamma * self.target_critic(
                [next_state_batch, target_actions], training=True
            )
            critic_value = self.critic_model([state_batch, action_batch], training=True)
            critic_loss = keras.ops.mean(keras.ops.square(y - critic_value))

        critic_grad = tape.gradient(critic_loss, self.critic_model.trainable_variables)
        critic_grad = [tf.clip_by_norm(g, 0.4) for g in critic_grad]
        self.critic_optimizer.apply_gradients(zip(critic_grad, self.critic_model.trainable_variables))

        with tf.GradientTape() as tape:
            actions = self.actor_model(state_batch, training=True)
            critic_value = self.critic_model([state_batch, actions], training=True)
            actor_loss = -keras.ops.mean(critic_value)

        actor_grad = tape.gradient(actor_loss, self.actor_model.trainable_variables)
        actor_grad = [tf.clip_by_norm(g, 0.2) for g in actor_grad]
        self.actor_optimizer.apply_gradients(zip(actor_grad, self.actor_model.trainable_variables))

    def learn(self):
        record_range = min(self.buffer_counter, self.buffer_capacity)
        batch_indices = np.random.choice(record_range, self.batch_size)

        state_batch = keras.ops.convert_to_tensor(self.state_buffer[batch_indices])
        action_batch = keras.ops.convert_to_tensor(self.action_buffer[batch_indices])
        reward_batch = keras.ops.cast(
            keras.ops.convert_to_tensor(self.reward_buffer[batch_indices]), dtype="float32"
        )
        next_state_batch = keras.ops.convert_to_tensor(self.next_state_buffer[batch_indices])

        self.update(state_batch, action_batch, reward_batch, next_state_batch)


def update_target(target, original, tau: float):
    target_weights = target.get_weights()
    original_weights = original.get_weights()

    for i in range(len(target_weights)):
        target_weights[i] = original_weights[i] * tau + target_weights[i] * (1 - tau)

    target.set_weights(target_weights)


def policy(state, noise_object, actor_model, lower_bound: float, upper_bound: float):
    sampled_actions = keras.ops.squeeze(actor_model(state))
    sampled_actions = sampled_actions.numpy() + noise_object()
    legal_action = np.clip(sampled_actions, lower_bound, upper_bound)
    return np.squeeze(legal_action)


def build_ddpg_agent(
    num_states: int,
    num_actions: int,
    gamma: float = 0.99,
    critic_lr: float = 0.0002,
    actor_lr: float = 0.0003,
    noise_sigma: float = 0.5,
    buffer_capacity: int = 50000,
    batch_size: int = 64,
):
    """Build a fresh actor/critic/target-network/buffer/noise bundle."""
    whitening = StateWhitening(num_states)
    whitening.fit(np.random.randn(1000, num_states))

    actor_model = get_actor(num_states, num_actions)
    critic_model = get_critic(num_states, num_actions, whitening)
    target_actor = get_actor(num_states, num_actions)
    target_critic = get_critic(num_states, num_actions, whitening)

    target_actor.set_weights(actor_model.get_weights())
    target_critic.set_weights(critic_model.get_weights())

    critic_optimizer = keras.optimizers.Adam(critic_lr)
    actor_optimizer = keras.optimizers.Adam(actor_lr)

    buffer = Buffer(
        actor_model,
        critic_model,
        target_actor,
        target_critic,
        actor_optimizer,
        critic_optimizer,
        gamma,
        num_states,
        num_actions,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
    )
    noise = GaussianNoise(mu=0.0, sigma=noise_sigma, size=num_actions)

    return buffer, noise, actor_model, critic_model, target_actor, target_critic
