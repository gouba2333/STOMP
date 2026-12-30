"""Optional PyTorch surface fit. Supply your own frozen SMPL model."""
import math
import torch
from torch.nn.functional import normalize


def huber(x):
    a = x.abs()
    return torch.where(a < 1, .5*x.square(), a-.5)


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def matrix(p):
    a, b = p.unbind(-2)
    a = normalize(a, dim=-1)
    b = normalize(b - (a*b).sum(-1, keepdim=True)*a, dim=-1)
    return torch.stack([a, b, torch.linalg.cross(a, b)], -2)


def log_rotation(r):
    diff = r - r.transpose(-1, -2)
    v = diff[..., [2, 0, 1], [1, 2, 0]] * .5
    cosine = (r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * .5
    sine = norm(v)
    factor = torch.atan2(sine, cosine) / sine.clamp_min(1e-7)
    return v * torch.where(sine < 1e-7, 1., factor)[..., None]


def shared_floor(low, support):
    """Pool valid actors and frames. low is the minimum sole z per body."""
    selected = low[(support.amax(-1) > .4) & torch.isfinite(low)]
    if not selected.numel():
        raise ValueError('No supported soles for floor estimation')
    return torch.quantile(selected.detach(), .5)


def ground_loss(vertices, groups, support, floor, height_weight=.32, penetration_weight=.32):
    """Apply support-gated height and unconditional one-sided penetration."""
    z = torch.stack([vertices[:, ids, 2].amin(-1) for ids in groups], -1) - floor
    height = (support*huber(z/.025)).sum()/support.sum().clamp_min(1)
    penetration = huber(torch.relu(-z.amin(-1)-.005)/.015).mean()
    return height_weight*height + penetration_weight*penetration


def fit(model, rotation, translation, shape, tri, bary, xy, valid, diag,
        K, rt, support, fps=20, floor=None, groups=None, depth=None,
        multiplier=1., steps=250, *, height_weight=.32, penetration_weight=.32):
    """Fit one uninterrupted actor. All tensors on the same device.

    rotation [T,24,3,3], translation [T,3], shape [T,10], tri and bary [P,3],
    xy [T,V,P,2], valid [T,V,P], diag [T,V], K [3,3] or [T,V,3,3],
    rt [T,V,3,4], support [T,4]. depth is optical depth [T] in metres.
    """
    for value in (multiplier, height_weight, penetration_weight):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Loss weights must be finite and nonnegative")
    if floor is not None and (groups is None or len(groups) != 4 or any(len(g) == 0 for g in groups)):
        raise ValueError("Supply four nonempty sole groups with floor")
    if len(rotation) < 3:
        raise ValueError('At least three frames required')
    model.eval().requires_grad_(False)
    r0 = rotation.detach().clone()
    r0[:, 10:12] = torch.eye(3, device=r0.device, dtype=r0.dtype)
    axis = rt[:, 0, 2, :3]
    scale = (.005*diag).clamp_min(1)
    weights = valid / valid.sum((0, 2), keepdim=True).clamp_min(1)
    xy = torch.where(valid.bool()[..., None], xy, 0.)
    foot = support[1:, [1, 1, 0, 3, 3, 2]] * support.new_tensor([.5, .5, 1, .5, .5, 1])
    sigma = rotation.new_tensor([100.] + [200.]*23)[None, :, None]

    def body(r, t):
        return model(global_orient=r[:, :1], body_pose=r[:, 1:], betas=shape,
                     pose2rot=False, transl=t)

    with torch.no_grad():
        initial = body(r0, translation).joints
        z = ((rt[:, :, 2, :3]*initial[:, :1]).sum(-1) + rt[:, :, 2, 3]).clamp_min(.1)
        metric = scale*z/K[..., 0, 0]
        start = translation.clone()
        if depth is not None:
            cam = -(rt[:, 0, :, :3].transpose(-1, -2) @ rt[:, 0, :, 3:])[..., 0]
            start += (depth/z[:, 0]-1)[:, None]*(initial[:, 0]-cam)

    p = torch.nn.Parameter(r0[:, :, :2].clone())
    trans = torch.nn.Parameter(start)
    opt = torch.optim.Adam([p, trans], lr=.003)
    for step in range(steps+1):
        opt.zero_grad(set_to_none=True)
        rot = matrix(p)
        r = torch.cat([rot[:, :10], r0[:, 10:12], rot[:, 12:]], 1)
        output = body(r, trans)
        j, v = output.joints, output.vertices
        if step == steps:
            return r.detach(), trans.detach(), j.detach()
        points = (v[:, tri]*bary[None, :, :, None]).sum(2)
        cam_points = points[:, None] @ rt[..., :3].transpose(-1, -2) + rt[:, :, None, :, 3]
        pixel = cam_points @ K.transpose(-1, -2)
        uv = pixel[..., :2]/pixel[..., 2:].clamp_min(.1)
        visual = (huber(norm(uv-xy)/scale[..., None])*weights).sum()
        gap = uv[1:-1] - .5*(uv[:-2]+uv[2:])
        visible = weights[1:-1]*valid[:-2]*valid[2:]
        visual += (huber(norm(gap)/scale[1:-1, :, None])*visible).sum()

        keep = .5*(log_rotation(r0.transpose(-1, -2) @ r)/.30).square().sum(-1).mean()
        velocity = log_rotation(r[:-1].transpose(-1, -2) @ r[1:])
        angular = (velocity.diff(dim=0)*fps**2/sigma).square().sum(-1).mean()
        acc = j[:, :24].diff(n=2, dim=0)*fps**2
        temporal = .005*(acc[:, 1:]/50).square().sum(-1).mean() + .15*(acc[:, 0]/20).square().mean()
        speed = norm(j[:, 29:35].diff(dim=0))*fps
        stance = (foot*huber(speed/(.15*3**.5))).sum()/foot.sum().clamp_min(1)
        shift = j[:, 1:22]-initial[:, 1:22] - (j[:, :1]-initial[:, :1])
        dz = (shift*axis[:, None]).sum(-1)
        average = .25*(dz[:-2]+2*dz[1:-1]+dz[2:])
        anchor = huber(average/(2.5*metric[1:-1, :1])).mean()
        smooth = huber(norm(acc[:, 1:22]-acc[:, :1]) /
                       (metric[1:-1].mean(1, keepdim=True)*1800)).mean()
        loss = visual + keep + angular + temporal + .06*multiplier*stance + anchor + smooth
        if floor is not None:
            loss += ground_loss(v, groups, support, floor, height_weight, penetration_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite surface objective')
        loss.backward()
        opt.step()
