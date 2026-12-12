"""Geometry in metres, radians and seconds. Grid arrays are indexed [y, x]."""
from dataclasses import dataclass, replace
from itertools import combinations
from math import hypot
import numpy as np


@dataclass(frozen=True)
class Scenario:
    name: str = "default"
    width: float = 25
    height: float = 25
    cell: float = 0.2
    lander: tuple[float, float] = (1.0, 3.0)
    starts: tuple[tuple[float, float, float], ...] = (
        (0.7, 2.6, -0.7),
        (1.5, 3.0, 0.7),
        (0.7, 3.4, np.pi / 2),
        (1.3, 2.6, -np.pi / 3),
        (1.3, 3.4, np.pi / 3),
    )
    # Radii interpolate the previous Surveyor and USGS quantiles at equal ranks.
    rocks: tuple[tuple[float, float, float], ...] = (
        (16.989, 16.141, 0.402),
        (17.079, 9.801, 0.3496875),
        (3.599, 17.903, 0.303125),
        (13.12, 7.861, 0.2766875),
        (23.13, 9.017, 0.25425),
        (9.842, 22.072, 0.2368125),
        (5.801, 15.525, 0.223125),
        (2.276, 20.676, 0.2113125),
        (19.562, 6.089, 0.2015),
        (21.767, 1.634, 0.1921875),
        (8.464, 3.886, 0.184875),
        (11.276, 19.803, 0.178125),
        (5.859, 1.455, 0.1725),
        (10.146, 5.064, 0.1671875),
        (2.402, 14.482, 0.162125),
        (7.531, 16.746, 0.1575),
        (5.08, 23.418, 0.153),
    )
    craters: tuple[tuple[float, float, float], ...] = (
        (15.444, 7.552, 1.754),
        (19.328, 21.496, 1.6025),
        (14.856, 17.571, 1.451),
        (13.472, 22.195, 1.358),
        (19.597, 1.327, 1.265),
        (17.69, 5.17, 1.2005),
        (20.754, 13.442, 1.136),
        (7.929, 10.735, 1.088),
        (23.896, 23.521, 1.04),
    )

    @property
    def drive_obstacles(self):
        return self.rocks + self.craters


def sample_layout(
    template: Scenario, rng: np.random.Generator, rover_radius: float
) -> Scenario:
    """Place the template's disks without overlap, keeping the launch area clear."""
    keep_clear = [(*template.lander, template.cell)]
    keep_clear.extend(
        (x, y, rover_radius + template.cell) for x, y, _ in template.starts
    )
    disks = []
    # Place the larger crater footprints first. Keep the order within each type.
    for _, _, radius in (*template.craters, *template.rocks):
        if 2 * radius > min(template.width, template.height):
            raise ValueError("Obstacle diameter exceeds the randomized map dimensions")
        for _ in range(1000):
            x = rng.uniform(radius, template.width - radius)
            y = rng.uniform(radius, template.height - radius)
            if all(hypot(x - a, y - b) > radius + r for a, b, r in keep_clear):
                disk = (x, y, radius)
                disks.append(disk)
                keep_clear.append(disk)
                break
        else:
            raise ValueError("Could not place all obstacles with clearance on this map")
    split = len(template.craters)
    return replace(template, craters=tuple(disks[:split]), rocks=tuple(disks[split:]))


@dataclass(frozen=True)
class Settings:
    T: int = 1500
    radius: float = 0.18
    speed: float = 0.075
    turn: float = np.pi / 2
    substeps: int = 8
    sensor: float = 2.0
    fov: float = np.pi / 2
    peer_range: float = 5.0
    lander_range: float = 8.0
    peer_capacity: int = 2
    lander_capacity: int = 3
    buffer: int = 175
    coverage_sync_cost_packets: int = 0


def segment_distance(start, end, point):
    delta = end - start
    length2 = delta @ delta
    fraction = np.clip((point - start) @ delta / length2, 0, 1) if length2 else 0.0
    return np.linalg.norm(start + fraction * delta - point)


def _clears_disks(a, b, disks, clearance):
    """Skip disks outside the swept segment's bounding box before the exact test."""
    left, bottom = np.minimum(a, b)
    right, top = np.maximum(a, b)
    for x, y, r in disks:
        radius = r + clearance
        if (
            left - radius <= x <= right + radius
            and bottom - radius <= y <= top + radius
        ):
            if segment_distance(a, b, np.array((x, y))) <= radius:
                return False
    return True


def contact(a, b, limit, rocks):
    return np.linalg.norm(a - b) < limit and _clears_disks(a, b, rocks, 0)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def advance(poses, speeds, targets, scenario, cfg):
    """One substep. Recheck stopped bodies until the simultaneous move is safe."""
    poses[:, 2] = wrap(
        poses[:, 2]
        + np.clip(
            wrap(targets - poses[:, 2]),
            -cfg.turn / cfg.substeps,
            cfg.turn / cfg.substeps,
        )
    )
    old = poses[:, :2]
    direction = np.column_stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])))
    new = old + direction * speeds[:, None] / cfg.substeps
    bounds = np.array((scenario.width, scenario.height))
    for i, (a, b) in enumerate(zip(old, new)):
        if (
            np.any(b < cfg.radius)
            or np.any(b > bounds - cfg.radius)
            or not _clears_disks(a, b, scenario.drive_obstacles, cfg.radius)
        ):
            new[i] = a
    while True:
        blocked = set()
        for i, j in combinations(range(len(old)), 2):
            if (
                segment_distance(old[i] - old[j], new[i] - new[j], np.zeros(2))
                <= 2 * cfg.radius
            ):
                blocked.update((i, j))
        if not blocked:
            break
        indices = list(blocked)
        new[indices] = old[indices]
    poses[:, :2] = new
