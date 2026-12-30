"""Selective transfer. World positions in metres, time in seconds."""
import numpy as np
from scipy.linalg import solve_banded


def evidence(height, speed):
    """Flow sole patches, ordered left heel/front then right heel/front."""
    return np.where((height >= -.03) & (height <= .05) & (speed >= 0),
                    np.maximum(1 - speed, 0), 0)


def align(flow, visual):
    """Rigid alignment of one window using centred hips and shoulders."""
    def torso(x):
        t = x[:, [1, 2, 16, 17]]
        return (t - t.mean(1, keepdims=True)).reshape(-1, 3)
    u, _, vh = np.linalg.svd(torso(flow).T @ torso(visual))
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh
    return flow[:, 0] @ rotation  # constant translation cancels in differences


def dot(a, b):
    return (a * b).sum(-1)


def solve(root, prior, camera, forward, support, length, fps, window, curvature):
    """One continuous track within one prior window. Return T x 3 offsets."""
    vec = root - camera
    distance = np.linalg.norm(vec, axis=1)
    if (distance < 1e-8).any() or length <= 0 or fps <= 0:
        raise ValueError("Invalid ray, leg length or sampling rate")
    ray = vec / distance[:, None]
    depth = dot(vec, forward)
    n = len(root)
    radius = int(fps / 4)
    target = np.empty(n)
    for i in range(n):
        j = slice(max(0, i-radius), i+radius+1)
        target[i] = np.median((root[j] + prior[i] - prior[j] - camera[i]) @ forward[i])
    ok = (depth > 0) & (target > 0)
    rhs = np.zeros(n)
    rhs[ok] = distance[ok] * (target[ok] / depth[ok] - 1)
    if n == 1:
        return np.zeros_like(vec)

    scale = length / fps
    speed = dot(np.diff(root, axis=0), ray[1:]) / scale
    p = support[1:].max(-1) / (1 + speed**2)
    weight = p / np.maximum(1-p, np.finfo('f').eps)
    diagonal = 1 + scale**2 * curvature
    diagonal[1:] += weight
    diagonal[:-1] += weight
    adjacent = -weight
    # Acceleration of the corrected world root. Include the linear term
    # from the visual trajectory, even for time-varying camera rays.
    beta = .1 * length**2 * window / max(window-2, 1)
    acc = np.diff(root, axis=0, n=2)
    for sl, coeff in [(slice(None, -2), 1), (slice(1, -1), -2), (slice(2, None), 1)]:
        diagonal[sl] += coeff**2 * beta
        rhs[sl] -= coeff * beta * dot(ray[sl], acc)
    adjacent[:-1] -= 2 * beta * dot(ray[:-2], ray[1:-1])
    adjacent[1:] -= 2 * beta * dot(ray[1:-1], ray[2:])
    matrix = np.zeros((5, n))
    matrix[2] = diagonal
    matrix[1, 1:] = matrix[3, :-1] = adjacent
    matrix[0, 2:] = matrix[4, :-2] = beta * dot(ray[:-2], ray[2:])
    return solve_banded((2, 2), matrix, rhs)[:, None] * ray


def transfer(joints, prior, camera, forward, support, owner, fps, window,
             curvature=None, frame=None):
    """Single actor. Negative owner marks missing observations. Never fill gaps."""
    x = np.asarray(joints, float)
    n = len(x)
    if frame is None:
        frame = np.arange(n)
    if curvature is None:
        curvature = np.zeros(n)
    out = x.copy()
    cuts = np.flatnonzero((np.diff(owner) != 0) | (np.diff(frame) != 1)) + 1
    for ids in np.split(np.arange(n), cuts):
        if not len(ids) or owner[ids[0]] < 0:
            continue
        a, b, c = [x[ids][:, pair] for pair in ([1, 2], [4, 5], [7, 8])]
        length = np.median((np.linalg.norm(a-b, axis=-1) + np.linalg.norm(b-c, axis=-1)).sum(1))
        arrays = [np.asarray(v[ids], float) for v in
                  (prior, camera, forward, support, curvature)]
        if not all(np.isfinite(v).all() for v in [x[ids], *arrays]):
            raise ValueError("Nonfinite data in a valid segment")
        if (arrays[3] < 0).any() or (arrays[3] > 1).any() or (arrays[4] < 0).any():
            raise ValueError("Invalid support or curvature")
        delta = solve(x[ids, 0], *arrays[:4], length, fps, window[ids[0]], arrays[4])
        out[ids] += delta[:, None]
    return out
