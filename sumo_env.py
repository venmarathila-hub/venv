"""
SUMO traffic simulation environment wrapper.

Interfaces with SUMO (Simulation of Urban MObility) via the TraCI API to simulate
a 4-way signalized intersection. Each episode begins by generating a new random
traffic demand file and launching a fresh SUMO process via TraCI.

State representation: the area around the intersection is discretized into a
(num_cells*2 + 4) x (num_cells*2 + 4) spatial grid. Each incoming lane maps to a
row or column of the grid, and vehicles are placed in cells according to their
distance from the intersection. Four feature maps (channels) are built for each
cell: number of cars, average speed, number of queued cars, and cumulative waiting
time. This 4-channel grid is returned as the observation for the RL agent.

Traffic light phases (defined in intersection.net.xml) follow the order:
  green phase  →  yellow phase  →  next green phase  →  ...
The phase constants at the top of the file allow action indices (0–3) to be
mapped to the correct SUMO phase codes.
"""

"""
SUMO traffic simulation environment wrapper.
"""

import os
import sys
import numpy as np
import traci
import sumolib

class Environment:
    def __init__(self):
        # Determine the TraCI command to launch SUMO
        if 'SUMO_HOME' in os.environ:
            tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
            sys.path.append(tools)
        else:
            sys.exit("Please declare environment variable 'SUMO_HOME'")
            
        self.sumo_cmd = [
            sumolib.checkBinary('sumo-gui'), # Use 'sumo-gui' for visual debugging
            '-n', os.path.join('intersection', 'intersection.net.xml'),
            '-r', os.path.join('intersection', 'routes.rou.xml'),
            '--no-step-log', 'true',
            '--waiting-time-memory', '10000'
        ]
        
        self.tls_id = "TL" # Based on your intersection.net.xml
        self.step_length = 10 # Seconds per green phase decision
        self.yellow_duration = 3
        
        # Grid parameters for state representation (Centered at 500, 500)
        self.grid_size = 24
        self.cell_length = 7 # Each cell represents a 7x7 meter area
        self.offset_x = 500 - (self.grid_size * self.cell_length) / 2
        self.offset_y = 500 - (self.grid_size * self.cell_length) / 2
        
        # Action space mapped to your specific phase indices
        self.green_phases = [0, 2, 4, 6]
        self.yellow_phases = [1, 3, 5, 7]
        self.current_phase_idx = 0

    def start_simulation(self):
        """Starts a new episode of the SUMO simulation."""
        traci.start(self.sumo_cmd)
        self.current_phase_idx = 0
        traci.trafficlight.setPhase(self.tls_id, self.green_phases[self.current_phase_idx])

    def close_simulation(self):
        """Closes the SUMO simulation safely."""
        traci.close()

    def get_state(self):
        """
        Converts the current traffic situation into a 4-channel 24x24 grid.
        Channels: 0=Car Count, 1=Avg Speed, 2=Queued Cars, 3=Cumulative Wait.
        """
        state = np.zeros((4, self.grid_size, self.grid_size))
        
        for vehicle_id in traci.vehicle.getIDList():
            x, y = traci.vehicle.getPosition(vehicle_id)
            
            # Map X, Y to grid indices
            grid_x = int((x - self.offset_x) / self.cell_length)
            grid_y = int((y - self.offset_y) / self.cell_length)
            
            # Ensure vehicle is within our detection grid bounds
            if 0 <= grid_x < self.grid_size and 0 <= grid_y < self.grid_size:
                speed = traci.vehicle.getSpeed(vehicle_id)
                wait_time = traci.vehicle.getAccumulatedWaitingTime(vehicle_id)
                
                # Channel 0: Count
                state[0, grid_y, grid_x] += 1
                
                # Channel 1: Sum of speed (averaged later)
                state[1, grid_y, grid_x] += speed
                
                # Channel 2: Queued (speed < 0.1 m/s)
                if speed < 0.1:
                    state[2, grid_y, grid_x] += 1
                    
                # Channel 3: Cumulative Wait Time
                state[3, grid_y, grid_x] += wait_time

        # Average out the speeds based on vehicle count per cell
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if state[0, i, j] > 0:
                    state[1, i, j] /= state[0, i, j]

        return state

    def get_cumulative_waiting_time(self):
        """Calculates total waiting time of all vehicles currently in the network."""
        total_wait = 0
        for vehicle_id in traci.vehicle.getIDList():
            total_wait += traci.vehicle.getAccumulatedWaitingTime(vehicle_id)
        return total_wait

    def step(self, action):
        """
        Applies an action (0-3), simulates time, and calculates the reward.
        Returns: next_state, reward, done
        """
        old_wait_time = self.get_cumulative_waiting_time()
        
        # 1. Handle Phase Switch & Yellow Light
        if action != self.current_phase_idx:
            # Set to yellow phase of current light
            traci.trafficlight.setPhase(self.tls_id, self.yellow_phases[self.current_phase_idx])
            for _ in range(self.yellow_duration):
                traci.simulationStep()
            
            # Set to new green phase
            self.current_phase_idx = action
            traci.trafficlight.setPhase(self.tls_id, self.green_phases[self.current_phase_idx])
            
        # 2. Simulate Green Phase duration
        for _ in range(self.step_length):
            traci.simulationStep()
            
        # 3. Calculate Reward (Decrease in total waiting time)
        new_wait_time = self.get_cumulative_waiting_time()
        reward = old_wait_time - new_wait_time # Positive if wait time decreased
        
        # 4. Check if episode is done
        done = traci.simulation.getMinExpectedNumber() == 0
        next_state = self.get_state()
        
        return next_state, reward, done