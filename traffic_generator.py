from pathlib import Path
import numpy as np

class RandomTraffic:
    def __init__(self, num_cars_to_generate=2000, max_step=5400, output_file="intersection/routes.rou.xml"):
        self.num_cars_to_generate = num_cars_to_generate
        self.max_step = max_step
        self.output_file = Path(output_file)

        # Routes where cars go straight or turn right
        self.straight_right_routes = [
            "N-W", "N-S",
            "S-E", "S-N",
            "W-S", "W-E",
            "E-N", "E-W"
        ]

        # Routes where cars turn left
        self.left_turn_routes = [
            "N-E",
            "S-W",
            "W-N",
            "E-S"
        ]

    def generate_arrival_times(self, rng):
        morning_rush = int(self.num_cars_to_generate * 0.40)
        normal_traffic = int(self.num_cars_to_generate * 0.35)
        evening_rush = self.num_cars_to_generate - morning_rush - normal_traffic

        morning_times = rng.normal(
            loc=self.max_step * 0.25,
            scale=self.max_step * 0.08,
            size=morning_rush
        )

        normal_times = rng.uniform(
            low=0,
            high=self.max_step,
            size=normal_traffic
        )

        evening_times = rng.normal(
            loc=self.max_step * 0.75,
            scale=self.max_step * 0.08,
            size=evening_rush
        )

        arrival_times = np.concatenate([morning_times, normal_times, evening_times])
        arrival_times = np.clip(arrival_times, 0, self.max_step)
        arrival_times = np.sort(np.rint(arrival_times).astype(int))

        return arrival_times

    def choose_route(self, rng):
        if rng.random() < 0.70:
            return rng.choice(self.straight_right_routes)
        else:
            return rng.choice(self.left_turn_routes)

    def write_route_definitions(self, routes_file):
        print("""<routes>
    <vType accel="1.0" decel="4.5" id="standard_car" length="5.0" minGap="2.5" maxSpeed="25" sigma="0.5"/>

    <route id="N-W" edges="N-TL TL-W"/>
    <route id="N-S" edges="N-TL TL-S"/>
    <route id="N-E" edges="N-TL TL-E"/>

    <route id="S-E" edges="S-TL TL-E"/>
    <route id="S-N" edges="S-TL TL-N"/>
    <route id="S-W" edges="S-TL TL-W"/>

    <route id="W-S" edges="W-TL TL-S"/>
    <route id="W-E" edges="W-TL TL-E"/>
    <route id="W-N" edges="W-TL TL-N"/>

    <route id="E-N" edges="E-TL TL-N"/>
    <route id="E-W" edges="E-TL TL-W"/>
    <route id="E-S" edges="E-TL TL-S"/>
""", file=routes_file)

    def generate_random_traffic(self, seed=42):
        rng = np.random.default_rng(seed)
        arrival_times = self.generate_arrival_times(rng)
        self.output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(self.output_file, "w") as routes_file:
            self.write_route_definitions(routes_file)

            for car_counter, step in enumerate(arrival_times):
                route = self.choose_route(rng)
                print(
                    f'    <vehicle id="{route}_{car_counter}" '
                    f'type="standard_car" '
                    f'route="{route}" '
                    f'depart="{step}" '
                    f'departLane="best" '
                    f'departSpeed="max"/>',
                    file=routes_file
                )
            print("</routes>", file=routes_file)

        print(f"Generated traffic file at: {self.output_file}")

if __name__ == "__main__":
    traffic = RandomTraffic(num_cars_to_generate=2000, max_step=5400)
    traffic.generate_random_traffic(seed=42)