"""State whitening and the SAC actor / twin-critic / value networks."""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions.normal import Normal


class StateWhitening:
    """Whitens observations using the eigendecomposition of their covariance."""

    def __init__(self, state_dim: int):
        self.mean = np.zeros(state_dim, dtype=np.float32)
        self.cov_inv_sqrt = np.eye(state_dim, dtype=np.float32)
        self.epsilon = 1e-6
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def fit(self, states: np.ndarray):
        self.mean = np.mean(states, axis=0).astype(np.float32)
        cov_matrix = np.cov(states, rowvar=False).astype(np.float32)
        eigvals, eigvecs = np.linalg.eigh(cov_matrix + self.epsilon * np.eye(len(cov_matrix)))
        self.cov_inv_sqrt = (eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T).astype(np.float32)

    def transform(self, states):
        if isinstance(states, torch.Tensor):
            states = states.detach().cpu().numpy()
        states = np.asarray(states, dtype=np.float64)
        mean_adj = states - np.asarray(self.mean, dtype=np.float64)
        cov_inv_sqrt = np.asarray(self.cov_inv_sqrt, dtype=np.float64)
        transformed = mean_adj @ cov_inv_sqrt
        return torch.tensor(transformed, dtype=torch.float32).to(self.device)


class CriticNetwork(nn.Module):
    def __init__(
        self,
        beta,
        input_dims,
        n_actions,
        whitening,
        fc1_dims=512,
        fc2_dims=256,
        name="critic",
        chkpt_dir="tmp/sac",
    ):
        super().__init__()
        self.name = name
        self.checkpoint_dir = chkpt_dir
        self.checkpoint_file = os.path.join(chkpt_dir, name + "_sac")
        self.whitening = whitening

        self.state_fc1 = nn.Linear(input_dims, fc1_dims)
        self.state_bn1 = nn.BatchNorm1d(fc1_dims)
        self.state_fc2 = nn.Linear(fc1_dims, fc2_dims)
        self.state_bn2 = nn.BatchNorm1d(fc2_dims)

        self.action_fc = nn.Linear(n_actions, fc1_dims)

        self.concat_fc1 = nn.Linear(fc1_dims + fc2_dims, fc2_dims)
        self.concat_fc2 = nn.Linear(fc2_dims, fc2_dims)
        self.q = nn.Linear(fc2_dims, 1)

        self.optimizer = optim.Adam(self.parameters(), lr=beta)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, state, action):
        whitened_state = self.whitening.transform(state)

        state_out = F.leaky_relu(self.state_fc1(whitened_state), negative_slope=0.01)
        state_out = self.state_bn1(state_out)
        state_out = F.leaky_relu(self.state_fc2(state_out), negative_slope=0.01)
        state_out = self.state_bn2(state_out)

        action_out = F.leaky_relu(self.action_fc(action), negative_slope=0.01)

        concat = torch.cat([state_out, action_out], dim=1)
        out = F.leaky_relu(self.concat_fc1(concat), negative_slope=0.01)
        out = F.leaky_relu(self.concat_fc2(out), negative_slope=0.01)
        return self.q(out)

    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_file))


class ValueNetwork(nn.Module):
    def __init__(
        self, beta, input_dims, whitening, fc1_dims=512, fc2_dims=256, name="value", chkpt_dir="tmp/sac"
    ):
        super().__init__()
        self.name = name
        self.checkpoint_dir = chkpt_dir
        self.checkpoint_file = os.path.join(chkpt_dir, name + "_sac")
        self.whitening = whitening

        self.fc1 = nn.Linear(input_dims, fc1_dims)
        self.bn1 = nn.BatchNorm1d(fc1_dims)
        self.fc2 = nn.Linear(fc1_dims, fc2_dims)
        self.bn2 = nn.BatchNorm1d(fc2_dims)
        self.v = nn.Linear(fc2_dims, 1)

        self.optimizer = optim.Adam(self.parameters(), lr=beta)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, state):
        whitened_state = self.whitening.transform(state)

        state_value = F.leaky_relu(self.fc1(whitened_state), negative_slope=0.01)
        state_value = self.bn1(state_value)
        state_value = F.leaky_relu(self.fc2(state_value), negative_slope=0.01)
        state_value = self.bn2(state_value)

        return self.v(state_value)

    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_file))


class ActorNetwork(nn.Module):
    def __init__(
        self,
        alpha,
        input_dims,
        max_action,
        fc1_dims=256,
        fc2_dims=256,
        n_actions=92,
        name="actor",
        chkpt_dir="tmp/sac",
    ):
        super().__init__()
        self.name = name
        self.checkpoint_dir = chkpt_dir
        self.checkpoint_file = os.path.join(chkpt_dir, name + "_sac")
        self.max_action = max_action
        self.reparam_noise = 1e-6

        self.fc1 = nn.Linear(input_dims, fc1_dims)
        self.bn1 = nn.BatchNorm1d(fc1_dims)
        self.fc2 = nn.Linear(fc1_dims, fc2_dims)
        self.bn2 = nn.BatchNorm1d(fc2_dims)
        self.mu = nn.Linear(fc2_dims, n_actions)
        self.sigma = nn.Linear(fc2_dims, n_actions)

        self.optimizer = optim.Adam(self.parameters(), lr=alpha)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, state):
        prob = F.leaky_relu(self.fc1(state), negative_slope=0.01)
        prob = self.bn1(prob)
        prob = F.leaky_relu(self.fc2(prob), negative_slope=0.01)
        prob = self.bn2(prob)

        mu = self.mu(prob)
        sigma = torch.clamp(self.sigma(prob), min=self.reparam_noise, max=1)

        return mu, sigma

    def sample_normal(self, state, reparameterize=True):
        mu, sigma = self.forward(state)
        probabilities = Normal(mu, sigma)

        actions = probabilities.rsample() if reparameterize else probabilities.sample()
        action = torch.tanh(actions) * torch.tensor(self.max_action).to(self.device)

        log_probs = probabilities.log_prob(actions)
        log_probs = log_probs - torch.log(1 - action.pow(2) + self.reparam_noise)
        log_probs = log_probs.sum(1, keepdim=True)

        return action, log_probs

    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_file))
