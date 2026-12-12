"""Fixed-size uniform-sampling replay buffer."""

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, max_size: int, input_shape: int, n_actions: int, device):
        self.mem_size = max_size
        self.mem_cntr = 0
        self.device = device

        self.state_memory = np.zeros((self.mem_size, input_shape), dtype=np.float32)
        self.new_state_memory = np.zeros((self.mem_size, input_shape), dtype=np.float32)
        self.action_memory = np.zeros((self.mem_size, n_actions), dtype=np.float32)
        self.reward_memory = np.zeros(self.mem_size, dtype=np.float32)
        self.terminal_memory = np.zeros(self.mem_size, dtype=bool)

    def store_transition(self, state, action, reward, state_, done):
        index = self.mem_cntr % self.mem_size

        self.state_memory[index] = state
        self.new_state_memory[index] = state_
        self.action_memory[index] = action
        self.reward_memory[index] = reward
        self.terminal_memory[index] = done

        self.mem_cntr += 1

    def sample_buffer(self, batch_size: int):
        max_mem = min(self.mem_cntr, self.mem_size)
        batch = np.random.choice(max_mem, batch_size)

        states = torch.tensor(self.state_memory[batch]).to(self.device)
        states_ = torch.tensor(self.new_state_memory[batch]).to(self.device)
        actions = torch.tensor(self.action_memory[batch]).to(self.device)
        rewards = torch.tensor(self.reward_memory[batch]).to(self.device)
        dones = torch.tensor(self.terminal_memory[batch]).to(self.device)

        return states, actions, rewards, states_, dones
