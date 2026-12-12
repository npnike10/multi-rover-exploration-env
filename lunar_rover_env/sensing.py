"""Shared terrain samples, line of sight and mission observability."""

from itertools import combinations

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree

from .world import Scenario, Settings, wrap


def _axis(length, radius, spacing, centers, anchors):
    """Include the boundary, actual starts and cell centers in the position mesh."""
    grid = np.arange(radius, length - radius, spacing)
    knots = np.concatenate((grid, centers, anchors, [radius, length - radius]))
    return np.unique(knots[(knots >= radius) & (knots <= length - radius)])


def _gap_knots(scenario, radius, spacing):
    """Refine near narrow passes and the tips of overlapping clearance disks."""
    knots = []
    for first, second in combinations(scenario.drive_obstacles, 2):
        a = np.array(first[:2])
        delta = second[:2] - a
        distance = np.linalg.norm(delta)
        r, s = first[2] + radius, second[2] + radius
        if distance <= abs(r - s) or distance > r + s + 2 * spacing:
            continue
        direction = delta / distance
        if distance > r + s:
            knots.append(a + direction * ((distance + r - s) / 2))
        else:
            offset = (r * r - s * s + distance * distance) / (2 * distance)
            midpoint = a + offset * direction
            perpendicular = np.array([-direction[1], direction[0]])
            half_chord = np.sqrt(max(0, r * r - offset * offset)) * perpendicular
            knots.extend((midpoint - half_chord, midpoint + half_chord))
    points = np.asarray(knots).reshape(-1, 2)
    return np.vstack([points + k * spacing / 4 for k in range(-3, 4)])


def _reachable_positions(scenario, radius, cells, spacing):
    """Flood-fill a rectangular mesh with individually checked horizontal/vertical edges."""
    starts = np.asarray(scenario.starts)
    anchors = np.vstack((starts[:, :2], _gap_knots(scenario, radius, spacing)))
    xs = _axis(scenario.width, radius, spacing, cells[0, :, 0], anchors[:, 0])
    ys = _axis(scenario.height, radius, spacing, cells[:, 0, 1], anchors[:, 1])
    # Even indices are vertices. Odd indices between vertices represent segments.
    graph = np.ones((2 * len(ys) - 1, 2 * len(xs) - 1), bool)
    graph[1::2, 1::2] = False
    for x, y, r in scenario.drive_obstacles:
        clearance = r + radius
        left = max(0, np.searchsorted(xs, x - clearance) - 1)
        right = min(len(xs), np.searchsorted(xs, x + clearance, side="right") + 1)
        bottom = max(0, np.searchsorted(ys, y - clearance) - 1)
        top = min(len(ys), np.searchsorted(ys, y + clearance, side="right") + 1)
        dx = xs[left:right] - x
        dy = ys[bottom:top] - y
        patch = graph[2 * bottom : 2 * top - 1, 2 * left : 2 * right - 1]
        patch[::2, ::2] &= dy[:, None] ** 2 + dx**2 > clearance**2
        # Minimum distance to each closed edge, even when both endpoints are clear.
        ex = np.maximum(0, np.maximum(dx[:-1], -dx[1:]))
        ey = np.maximum(0, np.maximum(dy[:-1], -dy[1:]))
        patch[::2, 1::2] &= dy[:, None] ** 2 + ex**2 > clearance**2
        patch[1::2, ::2] &= ey[:, None] ** 2 + dx**2 > clearance**2

    components = label(graph)[0][::2, ::2]
    seeds = components[
        np.searchsorted(ys, starts[:, 1]), np.searchsorted(xs, starts[:, 0])
    ]
    if not seeds.all():
        raise ValueError("Rover spawn lacks clearance")
    iy, ix = np.nonzero(np.isin(components, seeds))
    return np.column_stack((xs[ix], ys[iy]))


def _rock_samples(x, y, radius, cell):
    """Split the visible surface into arcs at grid lines and at most 1/64 turn."""
    angles = [np.linspace(0, 2 * np.pi, 65)]
    for origin, rotation in ((x, 0), (y, np.pi / 2)):
        lines = np.arange(
            np.ceil((origin - radius) / cell), np.floor((origin + radius) / cell) + 1
        )
        roots = np.arccos(np.clip((lines * cell - origin) / radius, -1, 1))
        angles.extend(
            ((rotation + roots) % (2 * np.pi), (rotation - roots) % (2 * np.pi))
        )
    edges = np.unique(np.concatenate(angles))
    mid = ((edges[1:] + edges[:-1]) / 2)[np.diff(edges) > 1e-12]
    return (x, y) + radius * np.column_stack((np.cos(mid), np.sin(mid)))


class TerrainSensor:
    """A passable or crater cell is sampled at its center. Rocks expose their surface."""

    def __init__(self, scenario: Scenario, cells: np.ndarray, crater_cells: np.ndarray):
        self.scenario = scenario
        self.cells = cells
        self.rocks = np.asarray(scenario.rocks, float).reshape(-1, 3)
        ground = np.ones(cells.shape[:2], bool)
        surfaces = []
        for x, y, r in self.rocks:
            ground &= (cells[..., 0] - x) ** 2 + (cells[..., 1] - y) ** 2 > r * r
            surfaces.append(_rock_samples(x, y, r, scenario.cell))
        points = np.vstack([cells[ground], *surfaces])
        inside = np.all(
            (points >= 0) & (points < (scenario.width, scenario.height)), axis=1
        )
        # Explicit layouts can have overlapping rocks. Exclude buried surfaces.
        for x, y, r in self.rocks:
            inside &= (points[:, 0] - x) ** 2 + (points[:, 1] - y) ** 2 >= r * r - 1e-12
        self.points = points[inside]
        self.tree = cKDTree(self.points)
        ij = np.floor(self.points / scenario.cell).astype(int)
        self.ids = ij[:, 1] * cells.shape[1] + ij[:, 0]
        self.hazard = np.ones(len(self.points), bool)
        self.hazard[: ground.sum()] = crater_cells[ground]

    @staticmethod
    def _clear(origins, targets, rocks):
        """A rock blocks a segment up to, but excluding, its visible endpoint."""
        dx, dy = (targets - origins).T
        length2 = dx * dx + dy * dy
        clear = np.ones(len(targets), bool)
        for x, y, r in rocks:
            ox, oy = ((x, y) - origins).T
            projection = ox * dx + oy * dy
            cross = ox * dy - oy * dx
            blocked = (
                (projection > 0)
                & (projection < length2 - 1e-12)
                & (cross * cross <= r * r * length2 + 1e-14 * length2)
            )
            clear &= ~blocked
        return clear

    def scan(self, pose, cfg: Settings):
        """Return cell IDs and classifications for one instantaneous scan."""
        origin = pose[:2]
        candidates = np.asarray(
            self.tree.query_ball_point(origin, cfg.sensor + 1e-12), int
        )
        if cfg.fov < 2 * np.pi:
            dx, dy = (self.points[candidates] - origin).T
            angle = wrap(np.arctan2(dy, dx) - pose[2])
            inside = (np.abs(angle) <= cfg.fov / 2 + 1e-12) | (
                dx * dx + dy * dy <= 1e-24
            )
            candidates = candidates[inside]
        offsets = self.rocks[:, :2] - origin
        nearby = (offsets**2).sum(axis=1) <= (cfg.sensor + self.rocks[:, 2]) ** 2
        visible = self._clear(origin, self.points[candidates], self.rocks[nearby])
        indices = candidates[visible]
        return self.ids[indices], self.hazard[indices]

    def observable(self, cfg: Settings, spacing: float = 0.05):
        """Union over headings, independent of the time budget and other movable bodies."""
        poses = _reachable_positions(self.scenario, cfg.radius, self.cells, spacing)
        mesh = cKDTree(poses)
        distances, nearest = mesh.query(self.points)
        eligible = np.zeros(self.cells.shape[:2], bool)
        depth = cfg.sensor + 1e-12
        possible = np.flatnonzero(distances <= depth)
        # One clear witness suffices. Most targets are themselves reachable centers.
        clear = self._clear(poses[nearest[possible]], self.points[possible], self.rocks)
        eligible.flat[self.ids[possible[clear]]] = True
        for index in possible[~clear]:
            if eligible.flat[self.ids[index]]:
                continue
            target = self.points[index]
            nearby = poses[mesh.query_ball_point(target, depth)]
            if self._clear(
                nearby, np.broadcast_to(target, nearby.shape), self.rocks
            ).any():
                eligible.flat[self.ids[index]] = True
        if not eligible.any():
            raise ValueError("No observable cells in this layout")
        eligible.setflags(write=False)
        return eligible
