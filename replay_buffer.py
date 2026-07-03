"""
Experience replay buffer for off-policy reinforcement learning.

Stores (state, action, reward, next_state) transitions in a fixed-size circular
deque. When the deque is full, the oldest experience is automatically evicted.
Random sampling from this buffer during training breaks the temporal correlation
between consecutive transitions, which stabilizes DQN training and prevents
the network from overfitting to recent experience.
"""

"""
Experience replay buffer for off-policy reinforcement learning.
"""

import random
from collections import deque

class ReplayBuffer:
    def __init__(self, capacity):
        # Fixed-size circular structure
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state):
        # Store past experiences
        self.buffer.append((state, action, reward, next_state))
    
    def sample(self, batch_size):
        # Random sampling to reduce consecutive experience connection
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states = zip(*batch)
        return states, actions, rewards, next_states
    
    def __len__(self):
        return len(self.buffer)