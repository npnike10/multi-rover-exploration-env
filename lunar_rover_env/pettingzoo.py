"""Optional simultaneous multi-agent interface. Install lunar-rover-env[pettingzoo]."""

from copy import deepcopy
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .env import Action, Environment
from .types import Observation, StepInfo
from .world import Scenario, Settings, wrap


class LunarRoverParallelEnv(ParallelEnv):
    """One agent per rover. The lander is a recipient. Each step advances one second."""

    metadata = {
        "name": "lunar_rover_v0",
        "render_modes": ["rgb_array"],
        "render_fps": 1,
    }

    def __init__(
        self,
        scenario: Scenario | None = None,
        settings: Settings = Settings(),
        render_mode: str | None = None,
        *,
        randomize_layout: bool | None = None,
    ) -> None:
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Supported render_mode is 'rgb_array' or None")
        self.render_mode = render_mode
        self.simulator = Environment(
            scenario, settings, randomize_layout=randomize_layout
        )
        scenario = self.simulator.scenario
        n = self.simulator.n
        self.possible_agents = [f"rover_{i}" for i in range(n)]
        self.agents: list[str] = []
        self.last_step_info: StepInfo | None = None
        shape = self.simulator.labels.shape

        action = spaces.Dict(
            motion=spaces.Box(
                np.array([0, -np.pi], np.float32),
                np.array([settings.speed, np.pi], np.float32),
            ),
            recipient=spaces.Discrete(n + 1),
        )
        observation = spaces.Dict(
            pose=spaces.Box(
                np.array([0, 0, -np.pi], np.float32),
                np.array([scenario.width, scenario.height, np.pi], np.float32),
            ),
            region=spaces.Box(0, 1, shape, np.int8),
            region_id=spaces.Discrete(n),
            lander=spaces.Box(
                np.zeros(2, np.float32),
                np.array([scenario.width, scenario.height], np.float32),
            ),
            terrain=spaces.Box(-1, 1, shape, np.int8),
            last_lander_coverage=spaces.Box(0, 1, shape, np.int8),
            lander_sync_age=spaces.Box(-1, settings.T, (1,), np.int64),
            remaining=spaces.Box(0, settings.T, (1,), np.int64),
            mask=spaces.Box(0, 1, (n + 1,), np.int8),
            features=spaces.Box(0, np.inf, (n + 1, 6), np.float32),
            ttl=spaces.Box(-1, np.inf, (n + 1,), np.float32),
        )
        self.action_spaces = {a: deepcopy(action) for a in self.possible_agents}
        self.observation_spaces = {
            a: deepcopy(observation) for a in self.possible_agents
        }
        self._team_space = spaces.Tuple(tuple(self.observation_spaces.values()))
        self.state_space = spaces.flatten_space(self._team_space)

    def action_space(self, agent: str) -> spaces.Dict:
        return self.action_spaces[agent]

    def observation_space(self, agent: str) -> spaces.Dict:
        return self.observation_spaces[agent]

    def _encode(self, observations: dict[int, Observation]) -> dict[str, dict]:
        encoded = {}
        for i, obs in observations.items():
            x, y, heading = obs["pose"]
            encoded[self.possible_agents[i]] = {
                "pose": np.array([x, y, wrap(heading)], dtype=np.float32),
                "region": obs["region"].astype(np.int8),
                "region_id": obs["region_id"],
                "lander": np.asarray(obs["lander"], dtype=np.float32),
                "terrain": obs["terrain"],
                "last_lander_coverage": obs["last_lander_coverage"].astype(np.int8),
                "lander_sync_age": np.array([obs["lander_sync_age"]], dtype=np.int64),
                "remaining": np.array([obs["remaining"]], dtype=np.int64),
                "mask": obs["mask"].astype(np.int8),
                "features": obs["features"].astype(np.float32),
                "ttl": np.full(obs["mask"].shape, -1, dtype=np.float32),
            }
        return encoded

    def reset(self, seed: int | None = None, options: dict | None = None):
        """Start a mission. A seed restarts layout sampling and seeds each agent's spaces."""
        if seed is not None:
            rng = np.random.default_rng(seed)
            for space in (
                *self.action_spaces.values(),
                *self.observation_spaces.values(),
            ):
                space.seed(int(rng.integers(2**32)))
        self.agents = self.possible_agents.copy()
        self.last_step_info = None
        return self._encode(self.simulator.reset(seed)), {a: {} for a in self.agents}

    def step(self, actions: dict[str, dict[str, Any]]):
        """Apply a joint action. An unavailable recipient resolves to hold."""
        if not self.agents:
            raise RuntimeError("Call reset() before starting another mission")
        if not isinstance(actions, dict) or actions.keys() != self.action_spaces.keys():
            raise ValueError("Supply one action for every rover")
        mask = self.simulator.action_mask()
        commands = {}
        infos = {}
        for i, agent in enumerate(self.agents):
            act = actions[agent]
            if not self.action_space(agent).contains(act):
                raise ValueError(f"Action outside the declared space for {agent}")
            speed, heading = map(float, act["motion"])
            requested = int(act["recipient"])
            recipient = requested if mask[i, requested] else i
            # Map float32 endpoints back to the exact native physical bounds.
            commands[i] = Action(
                min(speed, self.simulator.cfg.speed),
                float(np.clip(heading, -np.pi, np.pi)),
                recipient,
            )
            infos[agent] = {"requested_recipient": requested, "recipient": recipient}
        obs, reward, done, self.last_step_info = self.simulator.step(commands)
        agents = self.agents
        if done:
            self.agents = []
        return (
            self._encode(obs),
            dict.fromkeys(agents, reward),
            dict.fromkeys(agents, done),
            dict.fromkeys(agents, False),
            infos,
        )

    def state(self) -> np.ndarray:
        """Gymnasium-flattened local observations in rover order for a centralized critic."""
        observations = self._encode(self.simulator.observe())
        return spaces.flatten(
            self._team_space, tuple(observations[a] for a in self.possible_agents)
        )

    def render(self) -> np.ndarray | None:
        return self.simulator.render() if self.render_mode == "rgb_array" else None


def parallel_env(
    scenario: Scenario | None = None,
    settings: Settings = Settings(),
    render_mode: str | None = None,
    *,
    randomize_layout: bool | None = None,
) -> LunarRoverParallelEnv:
    """Create a parallel mission with randomized terrain or an explicit scenario."""
    return LunarRoverParallelEnv(
        scenario, settings, render_mode, randomize_layout=randomize_layout
    )
