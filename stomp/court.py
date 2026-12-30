"""Four-view sports adapter. Keypoint rays in world coordinates."""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def triangulate(rays, centers):
    """Robust closest point to calibrated lines, V x T x A x J x 3."""
    m = np.eye(3) - rays[..., None] * rays[..., None, :]
    b = m @ centers[:, :, None, None, :, None]
    w = np.ones(b.shape[:-2])
    for _ in range(8):
        x = np.linalg.solve((m*w[..., None, None]).sum(0),
                            (b*w[..., None, None]).sum(0))[..., 0]
        residual = np.linalg.norm((m @ x[..., None] - b)[..., 0], axis=-1)
        w = 1 / (1 + (residual/.06)**2)
    return x, w


def fit(rays, centers, support, fps, floor=None):
    """Lightweight joint-space alternative to parametric surface fitting."""
    x, w = triangulate(rays, centers)
    n = len(x)
    d = diags([-1., 1.], [0, 1], shape=(n-1, n))
    dd = diags([1., -2., 1.], [0, 1, 2], shape=(n-2, n))
    reg = (fps/20)**4 * dd.T @ dd
    feet = {15: 1, 16: 1, 17: 0, 18: 3, 19: 3, 20: 2}
    for a in range(x.shape[1]):
        for j in range(x.shape[2]):
            y = x[:, a, j]
            target = y.copy()
            for _ in range(4):
                err = np.linalg.norm(y-target, axis=1)
                weight = w[:, :, a, j].mean(0) / np.maximum(1, err/.08)
                system = reg + diags(weight)
                if j in feet:
                    v = np.linalg.norm(d @ y, axis=1)*fps
                    q = support[1:, a, feet[j]] / np.maximum(1, v/.26)
                    system = system + d.T @ diags((4 if floor is None else 16)*q) @ d
                    if floor is not None:
                        # Height and one-sided penetration apply only to z.
                        # Approximate the six sole regions by tracked landmarks.
                        height = y[:, 2] - floor
                        contact = support[:, a, feet[j]]
                        scale = .32 * (.06/.025)**2
                        pull = scale * contact / np.maximum(1, abs(height)/.025)
                        depth = np.maximum(0, -height-.005)
                        push = .32 * (.06/.015)**2 * (depth > 0) / np.maximum(1, depth/.015)
                        y[:, :2] = spsolve(system.tocsc(), weight[:, None]*target[:, :2])
                        rhs = weight*target[:, 2] + pull*floor + push*(floor-.005)
                        y[:, 2] = spsolve((system+diags(pull+push)).tocsc(), rhs)
                        continue
                y[:] = spsolve(system.tocsc(), weight[:, None]*target)
    # Compact observation order: face, shoulders, elbows, hips, knees,
    # ankles, six sole points, left and right wrists.
    b = x.swapaxes(0, 2).swapaxes(1, 2)
    pelvis = (b[9]+b[10])/2
    chest = (b[5]+b[6])/2
    spine = chest-pelvis
    joints = np.stack([pelvis, b[9], b[10], pelvis+.3*spine, b[11], b[12],
                       pelvis+.6*spine, b[13], b[14], pelvis+.87*spine,
                       (b[15]+b[16])/2, (b[18]+b[19])/2, chest,
                       (chest+b[5])/2, (chest+b[6])/2, b[:5].mean(0),
                       b[5], b[6], b[7], b[8], b[21], b[22], b[21], b[22]], 2)
    ray = pelvis - centers[0, :, None]
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    # Frozen secondary-view point-to-ray curvature at the two hips.
    cosine = (rays[1:, :, :, 9:11] * ray[None, :, :, None]).sum(-1)
    h = ((1-cosine**2).clip(0)*w[1:, :, :, 9:11]).mean(-1).sum(0)/.06**2
    return joints, h
