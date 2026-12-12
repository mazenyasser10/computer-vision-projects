"""Stretch goal: N-image stitching with automatic pairwise-order detection.

Every pair of images is matched. A pair is accepted as overlapping when its
RANSAC inlier count passes the Brown & Lowe (2007) test n_inliers > 8 + 0.3 *
n_matches. The accepted pairs form a weighted graph (weight = inliers); its
maximum spanning tree gives which image attaches to which. The tree's centre
becomes the reference frame (least distortion), and each image's homography to
the reference is the product of the pairwise homographies along its tree path.
Input order and file names therefore do not matter.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PairMatch:
    i: int
    j: int
    H_ji: np.ndarray       # maps points of image j into image i
    n_matches: int
    n_inliers: int


@dataclass
class Alignment:
    reference: int
    H_to_ref: dict                       # image index -> 3x3 homography into reference
    tree_edges: list                     # (parent, child) pairs of the spanning tree
    dropped: list = field(default_factory=list)  # images not connected to the panorama


def is_valid_pair(n_matches: int, n_inliers: int, min_inliers: int = 15) -> bool:
    return n_inliers >= min_inliers and n_inliers > 8 + 0.3 * n_matches


def max_spanning_tree(n: int, pairs: list) -> list:
    """Kruskal on edges sorted by descending inlier count. Returns PairMatch list."""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tree = []
    for p in sorted(pairs, key=lambda p: -p.n_inliers):
        ri, rj = find(p.i), find(p.j)
        if ri != rj:
            parent[ri] = rj
            tree.append(p)
    return tree


def _bfs(adj, start):
    dist, prev = {start: 0}, {start: None}
    q = deque([start])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v], prev[v] = dist[u] + 1, u
                q.append(v)
    return dist, prev


def align(n: int, pairs: list) -> Alignment:
    tree = max_spanning_tree(n, pairs)
    adj = {k: [] for k in range(n)}
    H = {}  # H[(a, b)] maps image b into image a
    for p in tree:
        adj[p.i].append(p.j)
        adj[p.j].append(p.i)
        H[(p.i, p.j)] = p.H_ji
        H[(p.j, p.i)] = np.linalg.inv(p.H_ji)

    # largest connected component
    seen, comps = set(), []
    for s in range(n):
        if s not in seen:
            comp = set(_bfs(adj, s)[0])
            seen |= comp
            comps.append(comp)
    comp = max(comps, key=len)

    # tree centre = node with minimum eccentricity
    ref = min(comp, key=lambda s: (max(_bfs(adj, s)[0].values()), s))
    _, prev = _bfs(adj, ref)
    H_to_ref = {ref: np.eye(3)}
    order = sorted(prev, key=lambda k: _bfs(adj, ref)[0][k])
    edges = []
    for k in order:
        if prev[k] is not None:
            H_to_ref[k] = H_to_ref[prev[k]] @ H[(prev[k], k)]
            H_to_ref[k] /= H_to_ref[k][2, 2]
            edges.append((prev[k], k))
    dropped = sorted(set(range(n)) - comp)
    return Alignment(ref, H_to_ref, edges, dropped)


def left_to_right(alignment: Alignment, shapes: list) -> list:
    """Image indices sorted by the x-position of their centre in the panorama."""
    xs = {}
    for k, Hk in alignment.H_to_ref.items():
        h, w = shapes[k][:2]
        c = Hk @ np.array([w / 2, h / 2, 1.0])
        xs[k] = c[0] / c[2]
    return sorted(xs, key=xs.get)
