"""Once-per-mission Euclidean Lloyd clustering and Hungarian assignment."""
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def hungarian(cost):
    """Square minimum-cost assignment by augmenting tight edges with dual potentials."""
    n = len(cost)
    row_price = np.zeros(n + 1)
    col_price = np.zeros(n + 1)
    owner = np.zeros(n + 1, int)
    parent = np.zeros(n + 1, int)
    for row in range(1, n + 1):
        owner[0] = row
        col = 0  # dummy root of this alternating tree
        slack = np.full(n + 1, np.inf)
        visited = np.zeros(n + 1, bool)
        while owner[col]:
            visited[col] = True
            active_row = owner[col]
            candidates = np.flatnonzero(~visited)
            reduced = (
                cost[active_row - 1, candidates - 1]
                - row_price[active_row]
                - col_price[candidates]
            )
            improved = candidates[reduced < slack[candidates]]
            parent[improved] = col
            slack[candidates] = np.minimum(reduced, slack[candidates])
            col = candidates[np.argmin(slack[candidates])]
            delta = slack[col]
            row_price[owner[visited]] += delta
            col_price[visited] -= delta
            slack[candidates] -= delta
        while col:
            previous = parent[col]
            owner[col] = owner[previous]
            col = previous
    return np.argsort(owner[1:])


def allocate(cells, starts):
    points = cells.reshape(-1, 2)
    with threadpool_limits(limits=1):
        fit = KMeans(
            len(starts),
            init=starts.copy(),
            n_init=1,
            algorithm="lloyd",
            tol=0,
            max_iter=10000,
            random_state=0,
        ).fit(points)
    centers = fit.cluster_centers_
    labels = np.linalg.norm(cells[..., None, :] - centers, axis=-1).argmin(axis=-1)
    if len(np.unique(labels)) != len(starts) or fit.n_iter_ == 10000:
        raise ValueError("Grid cannot support the requested stable partition")
    cost = np.linalg.norm(starts[:, None] - centers, axis=-1)
    return labels, centers, cost, hungarian(cost)
