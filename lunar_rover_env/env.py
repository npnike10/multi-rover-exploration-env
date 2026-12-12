from dataclasses import dataclass
from itertools import combinations
from collections.abc import Mapping
from numbers import Integral, Real
import numpy as np
from .allocation import allocate
from .types import Drop, Frame, Observation, PacketID, StepInfo, Transfer
from .sensing import TerrainSensor
from .world import Scenario, Settings, advance, contact, sample_layout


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
    origin_yx: tuple[int, int] = (0, 0)
    shape: tuple[int, int] = (0, 0)

    @classmethod
    def capture(cls, rover: int, time: int, interval: np.ndarray) -> "Packet":
        """Freeze the smallest rectangle of interval measurements, including unknown holes."""
        ys, xs = np.nonzero(interval >= 0)
        if not ys.size:
            return cls((rover, time), time, b"")
        y, x = int(ys.min()), int(xs.min())
        patch = interval[y : ys.max() + 1, x : xs.max() + 1]
        return cls(
            (rover, time), time, patch.tobytes(), origin_yx=(y, x), shape=patch.shape
        )

    @property
    def patch(self) -> np.ndarray:
        """Read-only classifications indexed relative to origin_yx."""
        return np.frombuffer(self.terrain, np.int8).reshape(self.shape)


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
        if not all(np.isfinite(lengths)) or min(lengths) <= 0:
            raise ValueError("Invalid physical scale")
        if not 0 < settings.fov <= 2 * np.pi:
            raise ValueError("Field of view must be in (0, 2π] radians")
        cost = settings.coverage_sync_cost_packets
        if (
            isinstance(cost, bool)
            or not isinstance(cost, Integral)
            or not 0 <= cost <= settings.lander_capacity
        ):
            raise ValueError(
                "Coverage sync cost must be an integer from zero to lander capacity"
            )
        extents = np.array([scenario.width, scenario.height])
        shape = extents / scenario.cell
        if min(shape) <= 0 or not np.allclose(shape, shape.round(), atol=1e-10, rtol=0):
            raise ValueError(
                "Region dimensions must be positive multiples of cell size"
            )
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
        self._sensor = TerrainSensor(self.scenario, self.cells, self._crater_cells)
        self._eligible = self._sensor.observable(self.cfg)
        self._eligible_count = int(self._eligible.sum())
        self._renderer = None
        self.t = 0
        self.poses = np.array(self.scenario.starts, float)
        self.labels, self.centroids, self.cost, self.assignment = allocate(
            self.cells, self.poses[:, :2]
        )
        self.maps = np.full((self.n, *self.labels.shape), -1, np.int8)
        self._interval = np.full_like(self.maps, -1)
        self._received = np.zeros(self.labels.shape, bool)
        self._feedback = np.zeros(self.maps.shape, bool)
        self._sync_time = np.full(self.n, -1, int)
        self.queues = [[] for _ in self.poses]
        self.sink = {}
        self.dropped = set()
        self.generated = set()
        self._sense()
        self._emit([])
        self._sync()
        return self.observe()

    def _sense(self):
        for pose, local, interval in zip(self.poses, self.maps, self._interval):
            ids, hazards = self._sensor.scan(pose, self.cfg)
            # A visible surface and clear ground can share a cell. Hazard wins.
            np.maximum.at(local.ravel(), ids, hazards)
            np.maximum.at(interval.ravel(), ids, hazards)

    def _sync(self):
        """Only a decision boundary can refresh a private lander cache."""
        direct = self.links()[: self.n, self.n]
        self._feedback[direct] = self._received
        self._sync_time[direct] = self.t

    def _sync_age(self, i):
        last = int(self._sync_time[i])
        return self.t - last if last >= 0 else -1

    def _trim(self, i, cause, events):
        q = self.queues[i]
        excess = max(0, len(q) - self.cfg.buffer)
        for packet in q[:excess]:
            self.dropped.add(packet.id)
            events.append((i, cause, packet.id))
        del q[:excess]

    def _emit(self, events):
        for i, q in enumerate(self.queues):
            packet = Packet.capture(i, self.t, self._interval[i])
            self._interval[i].fill(-1)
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

    def _capacity(self, recipient: int) -> int:
        """Payload budget on an active link after the optional feedback reservation."""
        if recipient == self.n:
            return self.cfg.lander_capacity - self.cfg.coverage_sync_cost_packets
        return self.cfg.peer_capacity

    def action_mask(self, links: np.ndarray | None = None) -> np.ndarray:
        """Available recipients, including hold, for each sender."""
        if links is None:
            links = self.links()
        mask = links[: self.n].copy()
        if self._capacity(self.n) == 0:
            mask[:, self.n] = False
        return mask

    def _fraction(self, bitmap: np.ndarray) -> float:
        return int(np.count_nonzero(bitmap & self._eligible)) / self._eligible_count

    @property
    def sensed_coverage(self) -> float:
        return self._fraction(np.any(self.maps >= 0, axis=0))

    @property
    def lander_coverage(self) -> float:
        return self._fraction(self._received)

    @property
    def coverage(self):
        """Compatibility alias for team sensed coverage."""
        return self.sensed_coverage

    def observe(self) -> dict[int, Observation]:
        """Return detached local observations keyed by rover ID."""
        links = self.links()
        mask = self.action_mask(links)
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
                last_lander_coverage=self._feedback[i].copy(),
                lander_sync_age=self._sync_age(i),
                remaining=self.cfg.T - self.t,
                mask=mask[i].copy(),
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
            received=self._received.copy(),
            sensed_coverage=self.sensed_coverage,
            lander_coverage=self.lander_coverage,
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
            cap = self._capacity(j)
            batch = self.queues[i][:cap]
            del self.queues[i][:cap]
            transfers.append((i, j, [p.id for p in batch]))
            if j == self.n:
                for packet in batch:
                    if packet.id not in self.sink:
                        self.sink[packet.id] = packet
                        deliveries.append(packet.id)
                        y, x = packet.origin_yx
                        height, width = packet.shape
                        self._received[y : y + height, x : x + width] |= (
                            packet.patch >= 0
                        )
            else:
                incoming[j].extend(batch)
        for j, batch in enumerate(incoming):
            self.queues[j].extend(batch)
            self._trim(j, "arrival", drops)
        return transfers, deliveries, drops

    def step(
        self, actions: Mapping[int, Action], *, record_substeps: bool = False
    ) -> tuple[dict[int, Observation], float, bool, StepInfo]:
        """Apply simultaneous actions over one second. Return observations, lander coverage gain, done and diagnostics."""
        if self.t == self.cfg.T:
            raise RuntimeError("Mission ended")
        links = self.links()
        mask = self.action_mask(links)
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
                or not mask[i, j]
                or not np.isfinite(a.heading_change)
                or not 0 <= a.speed <= self.cfg.speed
            ):
                raise ValueError(f"Invalid action for rover {i}")
            sends.append(int(j))
        before = tuple(map(len, self.queues))
        previous_coverage = self.lander_coverage
        transfers, deliveries, drops = self._route(sends)
        reward = self.lander_coverage - previous_coverage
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
            self._sync()
        sensed = self.sensed_coverage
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
            coverage=sensed,
            sensed_coverage=sensed,
            lander_coverage=self.lander_coverage,
            coverage_increment=reward,
            lander_sync_age=tuple(self._sync_age(i) for i in range(self.n)),
        )
        if record_substeps:
            info["substeps"] = substeps
        return self.observe(), reward, done, info
