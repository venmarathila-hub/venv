"""
Evaluation script for a trained DQN traffic signal control agent.

Loads a saved DQN model checkpoint and runs it in the SUMO traffic simulation for
a specified number of episodes with purely greedy action selection (no exploration).
At each step the model forward-pass picks the action with the highest Q-value.

Metrics tracked per episode:
  - sum_neg_reward: Cumulative negative reward (measures how much congestion was
    created; closer to 0 is better).
  - cumulative_waiting_times: Total vehicle-seconds of waiting time across the episode.

Both metrics are plotted and saved to the 'plots' directory after all episodes finish.
The checkpoint path is currently hard-coded inside `evaluate_dqn`; update it to point
to the model you wish to evaluate.
"""
"""
Evaluation script for a trained DQN traffic signal control agent.
"""
import os
import torch
from agent import DQNAgent
from sumo_env import Environment
import utils

def evaluate(checkpoint_path, episodes=1):
    # Initialize components
    env = Environment()
    agent = DQNAgent(action_space=4)
    
    # Load the trained model
    if os.path.exists(checkpoint_path):
        agent.online_net.load_state_dict(torch.load(checkpoint_path))
        agent.online_net.eval() # Set to evaluation mode
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print("Checkpoint not found!")
        return

    for episode in range(1, episodes + 1):
        env.start_simulation()
        state = env.get_state()
        cumulative_wait = 0
        done = False
        
        while not done:
            # Epsilon = 0 means purely greedy action selection (no exploration)
            action = agent.select_action(state, epsilon=0)
            next_state, reward, done = env.step(action)
            
            cumulative_wait += env.get_cumulative_waiting_time()
            state = next_state
            
        env.close_simulation()
        print(f"Evaluation Episode {episode} | Total Waiting Time: {cumulative_wait:.2f}")

if __name__ == "__main__":
    # Point this to your best saved model
    MODEL_PATH = "checkpoints\DQN_100ep_100batch_1782826305\model_ep100.pt"
    evaluate(MODEL_PATH)