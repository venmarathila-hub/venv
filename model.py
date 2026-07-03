"""
Deep Q-Network (DQN) architecture for traffic signal control.

Defines a convolutional neural network that takes a 4-channel 24x24 grid state
representing traffic conditions around an intersection (car counts, average speeds,
queued car counts, and cumulative waiting times at each spatial cell) and outputs
Q-values for each of the 4 possible traffic light phase actions. Weights are
initialized using Kaiming (He) normal initialization, which is suited for ReLU
activations and helps avoid vanishing/exploding gradients at the start of training.
"""
"""
Deep Q-Network (DQN) architecture for traffic signal control.
"""
import torch
import torch.nn as nn

class DQN(nn.Module):
    def __init__(self, action_space=4):
        super(DQN, self).__init__()
        
        # Input: 4 channels, 24x24 grid 
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=4, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        # 24 * 24 * 64 = 36864 flattened features
        self.fc = nn.Sequential(
            nn.Linear(36864, 256),
            nn.ReLU(),
            nn.Linear(256, action_space) # Outputs Q-values for 4 phase actions
        )

    def forward(self, x):
        return self.fc(self.conv(x))