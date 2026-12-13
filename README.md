# Multi-Rover Exploration Environment

A cooperative PettingZoo environment for lunar exploration and delay-tolerant communication. Rovers map terrain, carry data through outages and relay it to a stationary lander. The team maximizes the fraction of observable terrain **received at the lander** by the deadline.

## Installation

From the checkout with Python 3.11 or later, install the simulator and PettingZoo interface.

```bash
python -m pip install '.[pettingzoo]'
```

Use `python -m pip install .` for the native simulator and renderer alone.

## Usage

This example drives forward, uploads on direct contact and holds packets otherwise.

```python
import numpy as np
from lunar_rover_env.pettingzoo import parallel_env

env = parallel_env()
obs, _ = env.reset()
lander = len(env.possible_agents)
while env.agents:
    actions = {
        agent: {
            "motion": np.array([0.05, 0.0], dtype=np.float32),
            "recipient": lander if obs[agent]["mask"][lander] else i,
        }
        for i, agent in enumerate(env.agents)
    }
    obs, rewards, terminated, truncated, infos = env.step(actions)

metrics = env.last_step_info
print(f"At lander {metrics['lander_coverage']:.1%}, sensed {metrics['sensed_coverage']:.1%}")
env.close()
```

The native `Environment` accepts `Action` objects keyed by integer rover ID. Its `step` returns observations, a shared reward, a deadline flag and team diagnostics. PettingZoo exposes the same diagnostics through `last_step_info`. For skrl, use its [PettingZoo wrapper](https://skrl.readthedocs.io/en/latest/api/envs/multi_agents_wrapping.html).

## Environment

| Default | Value |
|---|---|
| Region | 25 × 25 m, 125 × 125 cells of 0.2 m |
| Team | Five rovers beside a lander at (1, 3) m |
| Mission | 1,500 one-second decisions, eight motion substeps per second |
| Motion | 0.18 m body radius, 0.075 m/s forward, 90°/s turning |
| Sensor | Forward 90° sector, 1.5 m depth |
| Terrain | 17 rocks and 9 craters |
| Radio | Peer links below 5 m at 2 packets/s, lander links below 8 m at 3 packets/s |
| Storage | 175 packets per rover, unlimited at the lander |

Each reset samples obstacle centers uniformly, rejecting overlap and reserving launch clearance. Sizes and starts stay fixed. For a reproducible sequence, seed the first reset and call `reset()` thereafter. Pass a `Scenario` for a fixed layout, or add `randomize_layout=True` to resample its obstacle positions. Supply one start per rover. `Settings` controls mission and vehicle parameters.

K-means partitions the grid before the first scan. Hungarian assignment allocates one region per rover. Rovers can cross region boundaries. Rocks obstruct motion, sensing and radio. Craters obstruct motion and allow sensing and radio across them.

### Actions and timing

Each rover chooses forward speed, a relative heading change in radians and one recipient. The rover's own index means hold, indices 0 through N−1 address rovers and N addresses the lander. PettingZoo converts unavailable recipients to hold. The native API raises `ValueError`.

1. At reset, each rover scans and queues its first packet. Before each decision, directly connected rovers receive the same lander snapshot.
2. Rovers send from pre-motion links and FIFO queues. Each sender transfers the smaller of its queue length and available capacity. Packets move one hop without copying. Incoming batches enter in sender-ID order. Overflow drops the oldest packets.
3. The lander merges simultaneous arrivals. Rovers then move and scan at every substep, including turns in place.
4. Each rover queues one 1,456-byte modeled packet per second, including while stationary. After the initial scan, each packet stores an immutable patch of just the preceding interval's measurements, including revisits. A lost measurement must be sensed again to enter a new packet.

Packets are generated at times 0 through T−1. At T, the last motion counts toward sensing only. The terminal observation retains the previous cache with its age advanced. PettingZoo returns `terminated=True`.

### Observations

Rovers observe their pose, assigned region, lander position, time remaining and cumulative local terrain. Arrays use `[y, x]` indexing. Terrain values are −1 for unknown, 0 for free and 1 for hazardous.

- `last_lander_coverage` is a private binary grid of cells received at the lander. It carries no terrain labels or in-transit packet information.
- `lander_sync_age` is −1 before first contact, with an empty bitmap. Direct contact refreshes the cache and resets age to zero regardless of the chosen action. Out of contact, the bitmap stays frozen and its age increases in seconds. Relays convey no updates.
- `mask` identifies available recipients. One-hop features encode self, lander, physical direct lander contact, queue length and the assigned centroid and node distances to the lander. Missing contact forecasts use `ttl=-1` per node in PettingZoo and `None` in the native API.

Feedback is free by default. Under the optional shared-bandwidth model, `Settings(coverage_sync_cost_packets=1)` reserves one packet equivalent per direct refresh, leaving two for that rover's upload. The cost can range from zero to the full lander link capacity. Full reservation masks the upload action. Peer capacity is independent.

PettingZoo's `state()` concatenates flattened local observations for centralized training. Global coverage metrics and the eligibility mask stay outside the policy inputs.

### Coverage and reward

Both coverage fractions use the same fixed set of observable cells. `sensed_coverage` measures the union of local discoveries. `lander_coverage` measures the union of delivered packet footprints. Every rover receives the increase in lander coverage each second. Summing one rover's undiscounted rewards gives final lander coverage. Repeated data adds zero reward.

At reset, the simulator approximates reachable rover positions on a 5 cm mesh with exact starts, grid centers, body-clear boundaries and extra samples near narrow gaps. It checks connecting segments against body-inflated obstacles and flood-fills from all starts. A cell qualifies if a reachable position can see it at some heading, independent of travel time. Very narrow passages or marginal sight lines can be sensitive to mesh resolution.

Live scans and eligibility use the same depth and rock occlusion tests. Sensing continues during turns and across sub-region boundaries. Ground and crater cells use their centers. Rock surfaces use arc midpoints split at cell boundaries and every 1/64 turn. A visible surface takes precedence over free ground in the same cell. Use `Settings(sensor=2.0)` to reproduce the previous depth or `Settings(fov=2*np.pi)` for 360° sensing.

Diagnostics report `delivered` and `increment` for unique packet counts, `coverage_increment` for the reward and `coverage` as an alias for `sensed_coverage`.

## Rendering

`Environment.render()` returns an RGB array. For PettingZoo use `parallel_env(render_mode="rgb_array")`. The evaluator view distinguishes unseen, sensed-only and delivered cells. A separate bitmap shows the lander's copy.

Call `write_replay(env, controller, "artifacts/replay")` from `lunar_rover_env.render` with a native environment and a controller accepting the environment and observations. It saves the initial layout PNG, timestep and substep GIFs, and a JSON trace. Pass `seed` to replay a specific layout.

## References

- Lozano-Cuadra et al. [Learning Decentralized Routing Policies via Graph Attention-based Multi-Agent Reinforcement Learning in Lunar Delay-Tolerant Networks](https://arxiv.org/abs/2510.20436).
- Nayak et al. [Multi-Robot Exploration for the CADRE Mission](https://www.federico.io/pdf/Nayak.Lim.ea.AURO25.pdf).
- Radii interpolate existing size quantiles derived from [Surveyor rock population fits, Table 2](https://doi.org/10.1029/2010JE003649) and the [USGS lunar-plains crater distribution](https://pubs.usgs.gov/pp/1046b/report.pdf). Positions are synthetic.

[MIT License](LICENSE)
