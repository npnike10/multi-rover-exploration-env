# Multi-Rover Exploration Environment

A cooperative multi-agent environment for exploration and delay-tolerant routing. Rovers map lunar terrain, generate packets, and relay them to a stationary lander. The objective is to deliver as many unique packets as possible by the deadline while meeting a team coverage target.

## Installation

Install the PettingZoo interface from the checkout with Python 3.11 or later.

```bash
python -m pip install '.[pettingzoo]'
```

Use `python -m pip install .` for the native simulator and renderer alone.

## Usage

This PettingZoo controller drives each rover forward and sends to the lander whenever a direct link is available.

```python
import numpy as np
from lunar_rover_env.pettingzoo import parallel_env

env = parallel_env()
obs, _ = env.reset(seed=42)
lander = len(env.possible_agents)
while env.agents:
    actions = {
        agent: {
            "motion": np.array([0.03, 0.0], dtype=np.float32),
            "recipient": lander if obs[agent]["mask"][lander] else i,
        }
        for i, agent in enumerate(env.agents)
    }
    obs, rewards, terminated, truncated, infos = env.step(actions)

print(env.last_step_info["delivered"], env.last_step_info["coverage"])
env.close()
```

The native `Environment` accepts `Action` objects keyed by integer rover ID. Its `step` returns observations, the team delivery increment, a deadline flag, and packet diagnostics. For skrl, use its [PettingZoo wrapper](https://skrl.readthedocs.io/en/latest/api/envs/multi_agents_wrapping.html).

## Environment

By default, three rovers explore a 26 × 14 m region with ten rocks and five craters. Each reset samples new obstacle centers uniformly within the boundary, rejecting overlaps and reserving clearance around the lander and rover starts. Sizes and starting poses stay fixed. Rocks block motion, sensing, and radio. Craters block motion and allow sensing and radio across them.

For a reproducible series of maps, call `reset(seed=42)` once, then `reset()` for subsequent episodes. Repeating `reset(seed=42)` replays the first map. This works with both `Environment` and `parallel_env`. Pass an explicit `Scenario` for a fixed map (`Scenario()` gives the original layout), or pass `randomize_layout=True` alongside a scenario to resample its obstacle positions. `Settings` controls mission and vehicle parameters.

### Action space

Every second, each rover chooses a forward speed (up to 0.05 m/s by default), a relative heading change in radians, and one routing recipient. Its own index means hold. Indices 0 through N−1 address rovers and N addresses the lander. A disconnected recipient resolves to hold in PettingZoo and raises `ValueError` in the native API.

Each rover generates one 1,456-byte packet per second. Transfers use the FIFO queues and links at the start of the timestep. Each sender can move up to its queue length or the link capacity, whichever is smaller. Default peer and lander links require distances strictly below 3.5 m and 8 m and carry one and three packets per timestep, respectively. Queue overflow drops the oldest packet.

### Observation space

Each rover sees its pose, assigned region, lander position, coverage target, remaining time, and local terrain grid. The default sensor radius is 0.8 m. Terrain cells are 0.5 m wide and store −1 for unknown, 0 for free, or 1 for hazardous. K-means and Hungarian assignment allocate regions before the first sweep. Rovers may cross region boundaries.

The one-hop mask identifies available recipients. Node features encode the self and lander flags, direct lander contact, queue length, and distances from the assigned centroid and node to the lander. Missing contact forecasts use `ttl=-1` per node in PettingZoo and `None` in the native API. PettingZoo's `state()` combines local observations for a centralized critic.

### Rewards and termination

All rovers receive the same unique-delivery increment. Count it once per timestep. Coverage is the fraction of grid cells observed by at least one rover. The default mission runs all 1,160 timesteps, with a 60% coverage target. At the deadline, PettingZoo returns `terminated=True`. Team diagnostics report deliveries, coverage, and shortfall separately.

## Rendering

`Environment.render()` returns an RGB array. With PettingZoo, use `parallel_env(render_mode="rgb_array")`. The evaluator view shades crater footprints by mapped area, including rims in surveyed cells. Rocks brighten in cells with a detected obstacle surface.

To record a seeded mission, call `write_replay(env, controller, "artifacts/replay", seed=42)` from `lunar_rover_env.render`. The controller receives the native environment and observations and returns one `Action` per rover. Recording produces an initial layout PNG, timestep and substep GIFs, and a JSON event trace.

## References

- Lozano-Cuadra et al. [Learning Decentralized Routing Policies via Graph Attention-based Multi-Agent Reinforcement Learning in Lunar Delay-Tolerant Networks](https://arxiv.org/abs/2510.20436).
- Nayak et al. [Multi-Robot Exploration for the CADRE Mission](https://www.federico.io/pdf/Nayak.Lim.ea.AURO25.pdf).
- Rock and crater counts use [Surveyor rock population fits, Table 2](https://doi.org/10.1029/2010JE003649) and the [USGS lunar-plains crater distribution](https://pubs.usgs.gov/pp/1046b/report.pdf). Positions are synthetic.

[MIT License](LICENSE)
