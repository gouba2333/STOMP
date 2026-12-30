"""Refit a 2 s boxing crop with a user-provided neutral SMPL body."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--multiplier', type=float, default=4.)
    parser.add_argument('--height-weight', type=float, default=.32)
    parser.add_argument('--penetration-weight', type=float, default=.32)
    parser.add_argument('--floor', type=float, default=0., help='Ground z in metres')
    parser.add_argument('--steps', type=int, default=250)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, default=Path('outputs/refit.npz'))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('Use at least one optimization step')
    import torch
    import smplx
    from .surface import fit

    torch.set_num_threads(2)
    model = smplx.SMPL(model_path=str(args.model), gender='neutral').to(args.device)
    with np.load('examples/boxing_refit.npz') as archive:
        obs = dict(archive)
    ids = obs['frame']
    with np.load('examples/boxing.npz') as archive:
        support = archive['support'][ids, 0]
        root = archive['joints'][ids, 0, 0]
        forward = archive['forward'][ids]
        camera = archive['camera'][ids]
        prior = archive['prior'][ids, 0]
        owner = archive['owner'][ids, 0]
    with np.load('examples/boxing_paper_motion.npz') as archive:
        pose = archive['pose'][ids, 0]
    # Use a local optical-depth initialization within each prior window.
    depth = []
    for i in range(len(ids)):
        keep = (abs(ids-ids[i]) <= 7) & (owner == owner[i])
        depth.append(np.median((root[keep]+prior[i]-prior[keep]-camera[i]) @ forward[i]))

    def tensor(x, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype, device=args.device)

    rotation = tensor(Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(-1, 24, 3, 3))
    shape = tensor(np.zeros((len(ids), 10)))
    with torch.no_grad():
        pelvis = model(betas=shape[:1]).joints[0, 0]
    groups = [tensor(obs[f'patch_{i}'], torch.long) for i in range(4)]
    r, t, j = fit(model, rotation, tensor(root)-pelvis, shape,
                  tensor(obs['tri'], torch.long), tensor(obs['bary']), tensor(obs['xy']),
                  tensor(obs['valid'], torch.bool), tensor(obs['diag']), tensor(obs['K']),
                  tensor(obs['rt']), tensor(support), fps=30, floor=args.floor, groups=groups,
                  depth=tensor(depth), multiplier=args.multiplier, steps=args.steps,
                  height_weight=args.height_weight, penetration_weight=args.penetration_weight)
    with torch.no_grad():
        mesh = model(global_orient=r[:, :1], body_pose=r[:, 1:], betas=shape,
                     transl=t, pose2rot=False)
        height = mesh.vertices[:, torch.cat(groups), 2].amin(1) - args.floor
    if not torch.isfinite(height).all():
        raise ValueError('Nonfinite fit')
    mm = height.cpu().numpy()*1000
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, frame=ids, rotation=r.cpu().numpy(),
                        translation=t.cpu().numpy(), joints=j.cpu().numpy(), sole_mm=mm)
    print(f'Median signed sole height {np.median(mm):.1f} mm | '
          f'frames deeper than 20 mm: {(mm < -20).sum()}/{len(ids)}')


if __name__ == '__main__':
    main()
