"""
DQN Agent for traffic signal control using reinforcement learning.

This module implements the Agent class, which manages the complete learning pipeline:
action selection via an epsilon-greedy policy, experience storage in a replay buffer,
periodic weight updates using the DQN or Double DQN (DDQN) algorithm, target network
synchronization (hard copy or soft Polyak update), gradient clipping for training
stability, periodic checkpoint saving, and metric logging to TensorBoard.

The agent wraps two DQN networks (online and target), an optimizer, a loss function,
and a ReplayBuffer. During training, `store_experience` is called every simulation
step to populate the buffer, and `step` is called after each episode to perform
gradient updates and synchronize the target network.
"""

"""
DQN Agent for traffic signal control using reinforcement learning.
"""

"""
DQN Agent for traffic signal control using reinforcement learning.
"""

import os
import torch
import torch.optim as optim
import torch.nn as nn
import random
import numpy as np # ADDED: Import numpy
from model import DQN
from replay_buffer import ReplayBuffer

class DQNAgent:
    def __init__(self, action_space=4, buffer_capacity=50000, lr=1e-3, gamma=0.99):
        self.action_space = action_space
        self.gamma = gamma
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.online_net = DQN(action_space).to(self.device)
        self.target_net = DQN(action_space).to(self.device)
        self.sync_networks()
        
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        
    def sync_networks(self):
        self.target_net.load_state_dict(self.online_net.state_dict())
        
    def select_action(self, state, epsilon):
        if random.random() < epsilon:
            return random.choice(range(self.action_space))
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.online_net(state_tensor)
                return torch.argmax(q_values).item()

    def store_experience(self, state, action, reward, next_state):
        self.replay_buffer.push(state, action, reward, next_state)

    def train_step(self, batch_size):
        if len(self.replay_buffer) < batch_size:
            return None
            
        states, actions, rewards, next_states = self.replay_buffer.sample(batch_size)
        
        # FIXED: Wrap lists in np.array() before converting to tensors to clear the warning
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        
        current_q = self.online_net(states).gather(1, actions)
        
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q = rewards + (self.gamma * max_next_q)
            
        loss = self.criterion(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return loss.item()

    def save_checkpoint(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.online_net.state_dict(), path)