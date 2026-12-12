"""Soft Actor-Critic agent: stochastic actor, twin critics, a value network,
and automatic entropy-temperature tuning."""

import numpy as np
import torch
import torch.nn.functional as F

from .buffer import ReplayBuffer
from .networks import ActorNetwork, CriticNetwork, StateWhitening, ValueNetwork


class Agent:
    def __init__(
        self,
        alpha=0.0033,
        beta=0.00093,
        input_dims=92,
        env=None,
        gamma=0.99,
        n_actions=92,
        max_size=10000,
        tau=0.0005,
        batch_size=64,
        reward_scale=1,
    ):
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.memory = ReplayBuffer(max_size, input_dims, n_actions, device=self.device)
        self.batch_size = batch_size
        self.n_actions = n_actions

        self.whitening = StateWhitening(input_dims)
        self.whitening.fit(np.random.randn(1000, input_dims))

        self.actor = ActorNetwork(alpha, input_dims, n_actions=n_actions, name="actor", max_action=1)
        self.target_actor = ActorNetwork(
            alpha, input_dims, n_actions=n_actions, name="actor", max_action=1
        )

        self.critic_1 = CriticNetwork(
            beta, input_dims, n_actions=n_actions, whitening=self.whitening, name="critic_1"
        )
        self.critic_2 = CriticNetwork(
            beta, input_dims, n_actions=n_actions, whitening=self.whitening, name="critic_2"
        )

        self.value = ValueNetwork(beta, input_dims, whitening=self.whitening, name="value")
        self.target_value = ValueNetwork(beta, input_dims, whitening=self.whitening, name="target_value")

        self.target_critic_1 = CriticNetwork(
            beta, input_dims, n_actions=n_actions, whitening=self.whitening, name="target_critic_1"
        )
        self.target_critic_2 = CriticNetwork(
            beta, input_dims, n_actions=n_actions, whitening=self.whitening, name="target_critic_2"
        )

        self.alpha = torch.tensor(0.1, requires_grad=True, device=self.actor.device)
        self.alpha_optimizer = torch.optim.Adam([self.alpha], lr=alpha)
        self.target_entropy = -n_actions

        self.scale = reward_scale
        self.update_network_parameters(tau=1)

    def choose_action(self, observation):
        state = torch.tensor([observation], dtype=torch.float).to(self.actor.device)
        self.actor.eval()
        action, _ = self.actor.sample_normal(state, reparameterize=False)
        self.actor.train()
        return action.cpu().detach().numpy()[0]

    def remember(self, state, action, reward, new_state, done):
        self.memory.store_transition(state, action, reward, new_state, done)

    def update_network_parameters(self, tau=None):
        tau = self.tau if tau is None else tau

        for target, source in (
            (self.target_critic_1, self.critic_1),
            (self.target_critic_2, self.critic_2),
            (self.target_actor, self.actor),
        ):
            target_params = dict(target.named_parameters())
            source_params = dict(source.named_parameters())
            for name in source_params:
                target_params[name].data.copy_(
                    tau * source_params[name].data + (1 - tau) * target_params[name].data
                )

    def save_models(self):
        self.actor.save_checkpoint()
        self.value.save_checkpoint()
        self.target_value.save_checkpoint()
        self.critic_1.save_checkpoint()
        self.critic_2.save_checkpoint()

    def load_models(self):
        self.actor.load_checkpoint()
        self.value.load_checkpoint()
        self.target_value.load_checkpoint()
        self.critic_1.load_checkpoint()
        self.critic_2.load_checkpoint()

    def learn(self):
        if self.memory.mem_cntr < self.batch_size:
            return None, None, None, None, None

        state, action, reward, new_state, done = self.memory.sample_buffer(self.batch_size)

        reward = reward.clone().detach().to(self.actor.device).float()
        done = done.clone().detach().to(self.actor.device)
        state_ = new_state.clone().detach().to(self.actor.device).float()
        state = state.clone().detach().to(self.actor.device).float()
        action = action.clone().detach().to(self.actor.device).float()

        value = self.value(state).view(-1).detach().clone()
        value_ = self.target_value(state_).view(-1).detach().clone()
        value_[done] = 0.0

        actions, log_probs = self.actor.sample_normal(state, reparameterize=False)
        log_probs = log_probs.view(-1)
        q1_new_policy = self.critic_1.forward(state, actions)
        q2_new_policy = self.critic_2.forward(state, actions)
        critic_value = torch.min(q1_new_policy, q2_new_policy).view(-1)

        self.value.optimizer.zero_grad()
        value_target = critic_value - self.alpha * log_probs
        value_loss = 0.5 * F.mse_loss(value, value_target)
        value_loss.backward(retain_graph=True)
        self.value.optimizer.step()

        actions, log_probs = self.actor.sample_normal(state, reparameterize=True)
        log_probs = log_probs.view(-1)
        q1_new_policy = self.critic_1.forward(state, actions)
        q2_new_policy = self.critic_2.forward(state, actions)
        critic_value = torch.min(q1_new_policy, q2_new_policy).view(-1)

        actor_loss = torch.mean(self.alpha * log_probs - critic_value)
        self.actor.optimizer.zero_grad()
        actor_loss.backward(retain_graph=True)
        self.actor.optimizer.step()

        self.critic_1.optimizer.zero_grad()
        self.critic_2.optimizer.zero_grad()
        q_hat = self.scale * reward + self.gamma * value_
        q1_old_policy = self.critic_1.forward(state, action).view(-1)
        q2_old_policy = self.critic_2.forward(state, action).view(-1)
        critic_1_loss = 0.5 * F.mse_loss(q1_old_policy, q_hat)
        critic_2_loss = 0.5 * F.mse_loss(q2_old_policy, q_hat)

        critic_loss = critic_1_loss + critic_2_loss
        critic_loss.backward()
        self.critic_1.optimizer.step()
        self.critic_2.optimizer.step()

        alpha_loss = -(self.alpha * (log_probs + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            self.alpha.clamp_(min=4.5e-5, max=7.4)

        self.update_network_parameters()

        return actor_loss.item(), critic_loss.item(), actor_loss.item(), alpha_loss.item(), self.alpha
