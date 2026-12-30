"""Run from the repository root with python -m stomp.demo boxing."""
import argparse
from pathlib import Path
import numpy as np

from .transfer import transfer


def reconstruct(data, grounded=False):
    owner = data['owner']
    x = data['joints'].astype(float)
    h = np.zeros_like(owner)
    if grounded:
        # A second paper depth pass would change the archived fit.
        result = data['ground_joints'].astype(float)
        return result, result[:, :, 0] - x[:, :, 0]
    result = x.copy()
    for a in range(owner.shape[1]):
        result[:, a] = transfer(x[:, a], data['prior'][:, a], data['camera'],
                                data['forward'], data['support'][:, a], owner[:, a],
                                int(data['fps']), data['window'][:, a], h[:, a])
    result[owner < 0] = np.nan
    return result, result[:, :, 0] - x[:, :, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sport', choices=['boxing', 'badminton'])
    parser.add_argument('--variant', choices=['paper', 'ground'], default='paper')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    parser.add_argument('--model', type=Path, help='Path to a licensed SMPL_NEUTRAL.pkl')
    parser.add_argument('--library', type=Path, help='Compiled draw.c shared library')
    args = parser.parse_args()
    if bool(args.model) != bool(args.library):
        parser.error('--model and --library must be supplied together')
    src = Path('examples') / args.sport
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f'{args.sport}_{args.variant}'
    with np.load(src.with_suffix('.npz')) as data:
        inputs = dict(data)
        if args.sport == 'boxing':
            from .tracking import replay
            with np.load(src.with_name('boxing_tracking.npz')) as tracks:
                keep = replay(tracks)
            if not np.array_equal(keep, inputs['owner'] >= 0):
                raise ValueError('Tracking changed. Refit the cached bodies before depth refinement.')
            inputs['owner'][~keep] = -1
        if args.variant == 'ground':
            with np.load(src.with_name(f'{args.sport}_ground.npz')) as cached:
                inputs['ground_joints'] = cached['joints']
        y, delta = reconstruct(inputs, args.variant == 'ground')
        valid = inputs['owner'] >= 0
        fps = int(data['fps'])
    with np.load(src.with_name(f'{dest.name}_motion.npz')) as motion:
        pose = motion['pose']
    pose[~valid] = np.nan
    np.savez_compressed(dest.with_suffix('.npz'), joints=y, valid=valid, pose=pose,
                        offset=delta, fps=fps)
    shift = np.linalg.norm(delta[valid], axis=-1)
    print(f'{len(y)/fps:.2f}s | {valid.sum()}/{valid.size} valid | '
          f'median displacement from visual fit {1000*np.median(shift):.2f} mm')
    preview = Path('previews') / f'{dest.name}.mp4'
    if args.model:
        from .render import render
        render(src.with_suffix('.mp4'), dest.with_suffix('.mp4'), y, valid, fps,
               pose, args.model, args.library)
        print('Rendered', dest.with_suffix('.mp4'))
    elif args.render:
        import shutil
        target = dest.with_suffix('.mp4')
        if target.resolve() != preview.resolve():
            shutil.copyfile(preview, target)
        print('Copied pre-rendered SMPL preview to', target)
    else:
        print('SMPL preview:', preview)


if __name__ == '__main__':
    main()
