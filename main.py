"""
Training entry point for the DQN traffic signal control agent.

Implements a two-phase training loop:
  Phase 1 (Simulation): For each episode, launches a SUMO simulation where the
    agent interacts with the environment step-by-step using an epsilon-greedy policy.
    Transitions (state, action, reward, next_state) are stored in the replay buffer.
    Epsilon decays linearly from 1.0 (random) to 0.0 (greedy) over all episodes.

  Phase 2 (Training): After the simulation closes, runs `epochs` gradient update
    steps by calling agent.step(), which samples batches from the replay buffer and
    updates the DQN weights.

Reward signal: the reward at each decision step is the decrease in total waiting
time from the previous step (positive reward when congestion improves, negative
when it worsens). Only negative rewards are accumulated for logging, as they
indicate how much harm was caused.

Outputs per experiment:
  - TensorBoard logs: negative reward, cumulative waiting time, and epsilon per episode.
  - Model checkpoints: saved to a hyperparameter-named subdirectory of 'checkpoints/'.
  - Training curve plots: saved to a hyperparameter-named subdirectory of 'plots/'.
"""
"""
Reward signal: the reward at each decision step is the decrease in total waiting
time from the previous step (positive reward when congestion improves, negative
when it worsens). Only negative rewards are accumulated for logging, as they
indicate how much harm was caused.

Outputs per experiment:
  - TensorBoard logs: negative reward, cumulative waiting time, and epsilon per episode.
  - Model checkpoints: saved to a hyperparameter-named subdirectory of 'checkpoints/'.
  - Training curve plots: saved to a hyperparameter-named subdirectory of 'plots/'.
"""

"""
Main training script for the TrafficController project.
This script orchestrates the DQN reinforcement learning process.
"""

"""
Main training script for the TrafficController project.
This script orchestrates the DQN reinforcement learning process.
"""

"""
Main training script for the TrafficController project.
This script orchestrates the DQN reinforcement learning process.
"""

import argparse
import time
import os
import utils
from agent import DQNAgent
from traffic_generator import RandomTraffic
from sumo_env import Environment
from torch.utils.tensorboard.writer import SummaryWriter

def parse_args():
    parser = argparse.ArgumentParser(description="Train DQN Traffic Controller")
    parser.add_argument("--episodes", type=int, default=5, help="Number of training episodes")
    parser.add_argument("--max_steps", type=int, default=5400, help="Maximum steps per episode")
    parser.add_argument("--batch_size", type=int, default=100, help="Batch size for training")
    return parser.parse_args()

def main():
    args = parse_args()
    
    experiment_name = f"DQN_{args.episodes}ep_{args.batch_size}batch_{int(time.time())}"
    utils.make_dir() 
    writer = SummaryWriter(log_dir=os.path.join("logs", experiment_name))
    
    traffic_gen = RandomTraffic()
    env = Environment()
    agent = DQNAgent(action_space=4)

    epsilon = 1.0
    epsilon_min = 0.01
    epsilon_decay = 0.995

    # ADDED: Tracking lists for plotting
    reward_history = []
    wait_time_history = []

    for episode in range(1, args.episodes + 1):
        print(f"--- Starting Episode {episode} ---")
        
        traffic_gen.generate_random_traffic(seed=episode)
        env.start_simulation()
        state = env.get_state()
        
        episode_negative_reward = 0
        cumulative_wait_time = 0
        step = 0
        done = False
        
        while step < args.max_steps and not done:
            action = agent.select_action(state, epsilon)
            next_state, reward, done = env.step(action)
            
            if reward < 0:
                episode_negative_reward += reward
            cumulative_wait_time += env.get_cumulative_waiting_time()
            
            agent.store_experience(state, action, reward, next_state)
            
            state = next_state
            step += 1
            
        env.close_simulation()
        
        if len(agent.replay_buffer) > args.batch_size:
            agent.train_step(args.batch_size)
        
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        
        # Record metrics
        reward_history.append(episode_negative_reward)
        wait_time_history.append(cumulative_wait_time)
        
        writer.add_scalar("Negative Reward", episode_negative_reward, episode)
        writer.add_scalar("Cumulative Waiting Time", cumulative_wait_time, episode)
        writer.add_scalar("Epsilon", epsilon, episode)
        
        print(f"Episode {episode} Complete | Neg Reward: {episode_negative_reward:.2f}")

        if episode % 10 == 0:
            agent.save_checkpoint(os.path.join("checkpoints", experiment_name, f"model_ep{episode}.pt"))

    writer.close()
    
    # ADDED: Generate and save standard static plots at the end of training
    print("Generating plots...")
    episodes_list = list(range(1, args.episodes + 1))
    
    utils.plot(episodes_list, reward_history, "Episode", "Negative Reward", 
               "Reward per Episode", "red", os.path.join("plots", f"{experiment_name}_reward.png"))
               
    utils.plot(episodes_list, wait_time_history, "Episode", "Cumulative Wait Time", 
               "Wait Time per Episode", "blue", os.path.join("plots", f"{experiment_name}_wait_time.png"))
    
    print("Training Complete. Plots saved to the 'plots' folder.")

if __name__ == "__main__":
    main()