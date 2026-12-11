"""Geometry in metres, radians and seconds. Grid arrays are indexed [y, x]."""
from dataclasses import dataclass, replace
from itertools import combinations
from math import hypot
import numpy as np


@dataclass(frozen=True)
class Scenario:
    name: str = "default"
    width: float = 26
    height: float = 14
    cell: float = 0.5
    lander: tuple[float, float] = (1.0, 3.0)
    starts: tuple[tuple[float, float, float], ...] = (
        (0.7, 2.6, -0.7),
        (1.5, 3.0, 0.7),
        (0.7, 3.4, np.pi / 2),
    )
    rocks: tuple[tuple[float, float, float], ...] = (
        (4.0, 2.55, 0.402),
        (8.0, 4.9, 0.309),
        (10.0, 1.1, 0.262),
        (12.5, 3.0, 0.231),
        (19.0, 7.0, 0.210),
        (4.0, 12.7, 0.193),
        (12.0, 13.6, 0.180),
        (24.4, 9.1, 0.170),
        (15.0, 2.9, 0.161),
        (9.0, 9.0, 0.153),
    )
    craters: tuple[tuple[float, float, float], ...] = (
        (23.9, 12.17, 1.754),
        (20.25, 12.47, 1.451),
        (1.4, 9.7, 1.265),
        (15.8, 11.4, 1.136),
        (23.2, 5.9, 1.040),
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
    T: int = 1160
    f: float = 0.60
    radius: float = 0.18
    speed: float = 0.05
    turn: float = np.pi / 2
    substeps: int = 8
    sensor: float = 0.8
    peer_range: float = 3.5
    lander_range: float = 8.0
    peer_capacity: int = 1
    lander_capacity: int = 3
    buffer: int = 8


def segment_distance(start, end, point):
    delta = end - start
    length2 = delta @ delta
    fraction = np.clip((point - start) @ delta / length2, 0, 1) if length2 else 0.0
    return np.linalg.norm(start + fraction * delta - point)


def contact(a, b, limit, rocks):
    return np.linalg.norm(a - b) < limit and all(
        segment_distance(a, b, np.array((x, y))) > r for x, y, r in rocks
    )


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
            or any(
                segment_distance(a, b, np.array((x, y))) <= r + cfg.radius
                for x, y, r in scenario.drive_obstacles
            )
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


def sweep(origin, terrain, cells, scenario, radius, crater_cells):
    delta = cells - origin
    distance = np.linalg.norm(delta, axis=-1)
    nearby = distance <= radius
    directions = delta[nearby] / np.maximum(distance[nearby, None], 1e-15)
    first = np.full(len(directions), np.inf)
    for x, y, r in scenario.rocks:
        offset = np.array((x, y)) - origin
        projection = directions @ offset
        discriminant = r * r - (offset @ offset - projection**2)
        entry = projection - np.sqrt(np.maximum(0.0, discriminant))
        hits = (discriminant >= 0) & (entry >= 0)
        first[hits] = np.minimum(first[hits], entry[hits])
    hit = first <= distance[nearby]
    ys, xs = np.where(nearby)
    terrain[ys[~hit], xs[~hit]] = np.maximum(
        crater_cells[ys[~hit], xs[~hit]], terrain[ys[~hit], xs[~hit]]
    )
    surfaces = origin + directions[hit] * first[hit, None]
    indices = np.floor(surfaces / scenario.cell).astype(int)
    terrain[indices[:, 1], indices[:, 0]] = 1
