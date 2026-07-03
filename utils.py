"""
Utility functions for training setup, configuration, and visualization.
"""
import os
import sys
import matplotlib.pyplot as plt
from sumolib import checkBinary

def make_dir():
    if not os.path.isdir("checkpoints"):
        os.makedirs("checkpoints")
        print("Created 'checkpoints' directory")
    if not os.path.isdir("logs"):
        os.makedirs("logs")
        print("Created 'logs' directory")
    if not os.path.isdir("plots"):
        os.makedirs("plots")
        print("Created 'plots' directory")

def plot(x, y, xlabel, ylabel, title, color, path):
    plt.figure(figsize=(8, 6))
    plt.plot(x, y, color=color)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.savefig(path)
    plt.close()

def sumo_configs(max_step, gui=False):
    if 'SUMO_HOME' in os.environ:
        tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
        sys.path.append(tools)
    else:
        sys.exit("Please set the SUMO_HOME environment variable")

    if gui:
        sumoBinary = checkBinary('sumo-gui')
    else:
        sumoBinary = checkBinary('sumo')

    sumo_cmd = [
        sumoBinary,
        "-c", os.path.join("intersection", "env.sumocfg"),
        "--no-step-log", "True",
        "--waiting-time-memory", str(max_step),
        "--log", "log.txt"
    ]
    return sumo_cmd

if __name__ == "__main__":
    make_dir()
    plot([1, 2, 3, 4, 5], [10, 20, 15, 30, 25],
         "Episode", "Reward", "Test Plot", "blue", "plots/test.png")
    cmd = sumo_configs(5400, gui=False)
    print("SUMO command:", cmd)