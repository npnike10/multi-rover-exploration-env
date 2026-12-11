from dataclasses import dataclass
from itertools import combinations
from collections.abc import Mapping
from numbers import Integral, Real
import numpy as np
from .allocation import allocate
from .types import Drop, Frame, Observation, PacketID, StepInfo, Transfer
from .world import Scenario, Settings, advance, contact, sample_layout, sweep


@dataclass(frozen=True)
class Action:
    speed: float = 0.0
    heading_change: float = 0.0
    recipient: int | None = None


@dataclass(frozen=True)
class Packet:
    id: PacketID
    created: int
    terrain: bytes
    size: int = 1456


class Environment:
    def __init__(
        self,
        scenario: Scenario | None = None,
        settings: Settings = Settings(),
        *,
        randomize_layout: bool | None = None,
    ) -> None:
        self._randomize_layout = (
            scenario is None if randomize_layout is None else randomize_layout
        )
        scenario = Scenario() if scenario is None else scenario
        self._template = scenario
        self._layout_rng = np.random.default_rng()
        self.cfg = settings
        self.n = len(scenario.starts)
        counts = (
            settings.T,
            settings.substeps,
            settings.buffer,
            settings.peer_capacity,
            settings.lander_capacity,
        )
        if any(not isinstance(x, Integral) or x <= 0 for x in counts):
            raise ValueError("Time, capacities and substeps must be positive integers")
        lengths = (
            scenario.cell,
            settings.radius,
            settings.speed,
            settings.turn,
            settings.sensor,
            settings.peer_range,
            settings.lander_range,
        )
        if (
            not all(np.isfinite(lengths))
            or min(lengths) <= 0
            or not 0 <= settings.f <= 1
        ):
            raise ValueError("Invalid physical scale or target")
        extents = np.array([scenario.width, scenario.height])
        shape = extents / scenario.cell
        if min(shape) <= 0 or not np.allclose(shape, shape.round(), atol=1e-10, rtol=0):
            raise ValueError("Arena dimensions must be positive multiples of cell size")
        width, height = shape.round().astype(int)
        if not 1 <= self.n <= width * height:
            raise ValueError(
                "Specify one start per rover, at most one rover per mission cell"
            )
        self.cells = (
            np.stack(np.meshgrid(np.arange(width), np.arange(height)), -1) + 0.5
        ) * scenario.cell
        starts = np.array(scenario.starts, float)
        if starts.shape != (self.n, 3) or not np.isfinite(starts).all():
            raise ValueError("Expected finite x, y, heading starts")
        if any(
            not np.isfinite((x, y, r)).all() or r <= 0
            for x, y, r in scenario.drive_obstacles
        ):
            raise ValueError("Invalid disk")
        lander = np.asarray(scenario.lander)
        fixed_disks = () if self._randomize_layout else scenario.drive_obstacles
        if (
            lander.shape != (2,)
            or not np.isfinite(lander).all()
            or np.any(lander < 0)
            or np.any(lander > extents)
            or any(np.linalg.norm(lander - (x, y)) <= r for x, y, r in fixed_disks)
        ):
            raise ValueError("Invalid lander location")
        for i, p in enumerate(starts[:, :2]):
            if (
                np.any(p < settings.radius)
                or np.any(p > extents - settings.radius)
                or any(
                    np.linalg.norm(p - q[:2]) <= 2 * settings.radius for q in starts[:i]
                )
                or any(
                    np.linalg.norm(p - (x, y)) <= r + settings.radius
                    for x, y, r in fixed_disks
                )
            ):
                raise ValueError("Rover spawn lacks clearance")
        self.reset()

    def reset(self, seed: int | None = None) -> dict[int, Observation]:
        """Start a mission. A seed restarts the random layout sequence."""
        if seed is not None:
            self._layout_rng = np.random.default_rng(seed)
        self.scenario = (
            sample_layout(self._template, self._layout_rng, self.cfg.radius)
            if self._randomize_layout
            else self._template
        )
        self._crater_cells = np.zeros(self.cells.shape[:2], dtype=bool)
        for x, y, radius in self.scenario.craters:
            self._crater_cells |= np.linalg.norm(self.cells - (x, y), axis=-1) <= radius
        self._renderer = None
        self.t = 0
        self.poses = np.array(self.scenario.starts, float)
        self.labels, self.centroids, self.cost, self.assignment = allocate(
            self.cells, self.poses[:, :2]
        )
        self.maps = np.full((self.n, *self.labels.shape), -1, np.int8)
        self.queues = [[] for _ in self.poses]
        self.sink = {}
        self.dropped = set()
        self.generated = set()
        self._sense()
        self._emit([])
        return self.observe()

    def _sense(self):
        for pose, terrain in zip(self.poses, self.maps):
            sweep(
                pose[:2],
                terrain,
                self.cells,
                self.scenario,
                self.cfg.sensor,
                self._crater_cells,
            )

    def _trim(self, i, cause, events):
        q = self.queues[i]
        excess = max(0, len(q) - self.cfg.buffer)
        for packet in q[:excess]:
            self.dropped.add(packet.id)
            events.append((i, cause, packet.id))
        del q[:excess]

    def _emit(self, events):
        for i, q in enumerate(self.queues):
            packet = Packet((i, self.t), self.t, self.maps[i].tobytes())
            self.generated.add(packet.id)
            q.append(packet)
            self._trim(i, "generation", events)

    def links(self):
        nodes = np.vstack((self.poses[:, :2], self.scenario.lander))
        mask = np.eye(len(nodes), dtype=bool)
        for i, j in combinations(range(len(nodes)), 2):
            limit = self.cfg.lander_range if j == self.n else self.cfg.peer_range
            mask[i, j] = mask[j, i] = contact(
                nodes[i], nodes[j], limit, self.scenario.rocks
            )
        return mask

    @property
    def coverage(self):
        return np.any(self.maps >= 0, axis=0).mean().item()

    def observe(self) -> dict[int, Observation]:
        """Return detached local observations keyed by rover ID."""
        links = self.links()
        lander = self.scenario.lander
        region_dist = np.linalg.norm(self.centroids[self.assignment] - lander, axis=1)
        node_dist = np.linalg.norm(self.poses[:, :2] - lander, axis=1)
        actors = {}
        for i in range(self.n):
            features = np.zeros((self.n + 1, 6))
            for j in np.flatnonzero(links[i]):
                features[j] = (
                    (0, 1, 1, 0, 0, 0)
                    if j == self.n
                    else (
                        i == j,
                        0,
                        links[j, -1],
                        len(self.queues[j]),
                        region_dist[j],
                        node_dist[j],
                    )
                )
            actors[i] = dict(
                pose=self.poses[i].copy(),
                region=self.labels == self.assignment[i],
                region_id=int(self.assignment[i]),
                lander=tuple(lander),
                terrain=self.maps[i].copy(),
                f=self.cfg.f,
                remaining=self.cfg.T - self.t,
                mask=links[i].copy(),
                features=features,
                ttl=None,
            )
        return actors

    def render(self) -> np.ndarray:
        """Return the current team diagnostic view as a detached uint8 RGB array."""
        if self._renderer is None:
            from .render import Renderer

            self._renderer = Renderer(self)
        return np.array(self._renderer.draw(self.snapshot()))

    def snapshot(self) -> Frame:
        """Capture the current decision boundary for delayed rendering."""
        return self._snapshot(self.t)

    def _snapshot(self, time: float) -> Frame:
        terrain = self.maps.max(axis=0)
        return Frame(
            time=time,
            poses=self.poses.copy(),
            links=self.links(),
            queues=tuple(map(len, self.queues)),
            observed=terrain >= 0,
            occupied=terrain == 1,
            delivered=len(self.sink),
        )

    def _route(
        self, sends: list[int]
    ) -> tuple[list[Transfer], list[PacketID], list[Drop]]:
        """Stage all outgoing transfers before appending arrivals in sender order."""
        transfers, deliveries, drops = [], [], []
        incoming = [[] for _ in self.queues]
        for i, j in enumerate(sends):
            if i == j:
                continue
            cap = self.cfg.lander_capacity if j == self.n else self.cfg.peer_capacity
            batch = self.queues[i][:cap]
            del self.queues[i][:cap]
            transfers.append((i, j, [p.id for p in batch]))
            if j == self.n:
                for packet in batch:
                    if packet.id not in self.sink:
                        self.sink[packet.id] = packet
                        deliveries.append(packet.id)
            else:
                incoming[j].extend(batch)
        for j, batch in enumerate(incoming):
            self.queues[j].extend(batch)
            self._trim(j, "arrival", drops)
        return transfers, deliveries, drops

    def step(
        self, actions: Mapping[int, Action], *, record_substeps: bool = False
    ) -> tuple[dict[int, Observation], int, bool, StepInfo]:
        """Apply simultaneous actions over one second. Return observations, increment, done and diagnostics."""
        if self.t == self.cfg.T:
            raise RuntimeError("Mission ended")
        links = self.links()
        if set(actions) != set(range(self.n)):
            raise ValueError("Supply one action for every rover")
        sends = []
        for i in range(self.n):
            a = actions[i]
            if (
                not isinstance(a, Action)
                or not isinstance(a.speed, Real)
                or not isinstance(a.heading_change, Real)
            ):
                raise ValueError(
                    f"Expected an Action with scalar motion commands for rover {i}"
                )
            j = i if a.recipient is None else a.recipient
            if (
                not isinstance(j, Integral)
                or not 0 <= j <= self.n
                or not links[i, j]
                or not np.isfinite(a.heading_change)
                or not 0 <= a.speed <= self.cfg.speed
            ):
                raise ValueError(f"Invalid action for rover {i}")
            sends.append(int(j))
        before = tuple(map(len, self.queues))
        transfers, deliveries, drops = self._route(sends)
        speeds = np.array([actions[i].speed for i in range(self.n)])
        targets = self.poses[:, 2] + [actions[i].heading_change for i in range(self.n)]
        substeps = []
        for index in range(1, self.cfg.substeps + 1):
            advance(self.poses, speeds, targets, self.scenario, self.cfg)
            self._sense()
            if record_substeps and index < self.cfg.substeps:
                substeps.append(self._snapshot(self.t + index / self.cfg.substeps))
        self.t += 1
        done = self.t == self.cfg.T
        if not done:
            self._emit(drops)
        info = StepInfo(
            timestep=self.t - 1,
            links=links,
            recipients=sends,
            before=before,
            after=tuple(map(len, self.queues)),
            transfers=transfers,
            drops=drops,
            deliveries=deliveries,
            increment=len(deliveries),
            delivered=len(self.sink),
            coverage=self.coverage,
            shortfall=max(0.0, self.cfg.f - self.coverage),
        )
        if record_substeps:
            info["substeps"] = substeps
        return self.observe(), len(deliveries), done, info
