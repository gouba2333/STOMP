import unittest
import numpy as np

from stomp.demo import reconstruct
from stomp.render import hold_last
from stomp.transfer import solve, align, evidence


class TestTransfer(unittest.TestCase):
    def test_hold(self):
        x = np.load('examples/boxing_ground.npz')['joints']
        valid = np.isfinite(x[:, :, 0, 0])
        y = hold_last(x, valid)
        np.testing.assert_array_equal(y[valid], x[valid])
        self.assertEqual((~valid).sum(), 12)
        for i, actor in zip(*np.where(~valid)):
            np.testing.assert_array_equal(y[i, actor], y[i-1, actor])
        self.assertTrue(np.isnan(x[~valid]).all())

    def test_split_and_rays(self):
        data = dict(np.load('examples/boxing.npz'))
        y, delta = reconstruct(data)
        ok = data['owner'] >= 0
        self.assertTrue(np.isnan(y[~ok]).all())
        vec = data['joints'][:, :, 0].astype(float)-data['camera'][:, None]
        np.testing.assert_allclose(np.cross(vec[ok], delta[ok]), 0, atol=1e-10)
        np.testing.assert_allclose((y-y[:, :, :1])[ok],
                                   (data['joints'].astype(float)-data['joints'][:, :, :1])[ok],
                                   atol=1e-10)
        data['prior'][:727, 0] *= -10
        other, _ = reconstruct(data)
        np.testing.assert_array_equal(y[735:], other[735:])

    def test_moving_camera_dense_reference(self):
        rng = np.random.default_rng(5)
        n = 12
        root = rng.normal(0, .05, (n, 3)) + [0, 0, 4]
        camera = rng.normal(0, .1, (n, 3))
        forward = np.tile([0., 0., 1.], (n, 1))
        q = rng.uniform(0, .85, (n, 4))
        prior = rng.normal(0, .01, (n, 3))
        h = rng.uniform(0, 100, n)
        delta = solve(root, prior, camera, forward, q, 1.7, 20, 120, h)
        vec = root-camera
        ray = vec/np.linalg.norm(vec, axis=1, keepdims=True)
        target = []
        for i in range(n):
            ids = np.arange(n)[abs(np.arange(n)-i) <= 5]
            z = np.median((root[ids]-prior[ids]+prior[i]-camera[i])[:, 2])
            target.append((z-vec[i, 2])/ray[i, 2])
        d = np.diff(np.eye(n), axis=0)
        p = q[1:].max(1)/(1+(((d @ root)*ray[1:]).sum(1)/.085)**2)
        acc = np.diff(d, axis=0)
        mat = np.diag(1+h*.085**2) + d.T @ np.diag(p/(1-p)) @ d
        rhs = np.array(target)
        for k in range(3):
            a = acc*ray[:, k]
            beta = .1*1.7**2*120/118
            mat += beta*a.T @ a
            rhs -= beta*a.T @ (acc @ root[:, k])
        np.testing.assert_allclose(delta, ray*np.linalg.solve(mat, rhs)[:, None], atol=1e-10)

    def test_evidence_and_alignment(self):
        np.testing.assert_allclose(evidence(np.array([0, .1, 0]), np.array([.25, 0, 2])), [.75, 0, 0])
        x = np.random.default_rng(3).normal(size=(10, 24, 3))
        np.testing.assert_allclose(align(x, x+10), x[:, 0], atol=1e-12)

    def test_court(self):
        data = dict(np.load('examples/badminton.npz'))
        y, _ = reconstruct(data)
        data['ground_joints'] = np.load('examples/badminton_ground.npz')['joints']
        g, _ = reconstruct(data, True)
        self.assertTrue(np.isfinite(g).all())
        self.assertEqual(g.shape, (681, 2, 24, 3))
        np.testing.assert_allclose(g, data['ground_joints'])
        self.assertEqual(data['fps'], 30)
        self.assertTrue(np.isfinite(y).all())

    def test_preview_pairs(self):
        import cv2
        for sport, frames in [('boxing', 900), ('badminton', 681)]:
            valid = np.load(f'examples/{sport}.npz')['owner'] >= 0
            for variant in ['paper', 'ground']:
                name = f'{sport}_{variant}'
                pose = np.load(f'examples/{name}_motion.npz')['pose']
                self.assertEqual(pose.shape, (frames, 2, 24, 3))
                self.assertTrue(np.isfinite(pose[valid]).all())
                held = hold_last(pose, valid)
                if sport == 'boxing':
                    for i, actor in zip(*np.where(~valid)):
                        np.testing.assert_equal(held[i, actor], held[i-1, actor])
                cap = cv2.VideoCapture(f'previews/{name}.mp4')
                self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), frames)
                self.assertEqual(cap.get(cv2.CAP_PROP_FPS), 30)
                cap.release()

    def test_net_depth(self):
        from stomp.render import draw_net, camera_path, H, W
        roots = np.tile([[3.05, 3., 1.], [3.05, 10.4, 1.]], (12, 1, 1))
        eyes, rotations = camera_path(roots, False)
        for eye, rot in zip(eyes, rotations):
            image = np.full((H, W, 3), 245, np.uint8)
            depth = np.full((H, W), np.inf, np.float32)
            depth[:, :W//2] = 1.
            draw_net(image, depth, eye, rot, 1000)
            self.assertTrue((image[:, :W//2] == 245).all())
            self.assertTrue((image[:, W//2:] < 240).any())

    def test_release_assets(self):
        import csv
        import re
        from pathlib import Path
        readme = Path('README.md').read_text(encoding='utf-8')
        for path in re.findall(r'\]\(([^)]+)\)', readme):
            if not path.startswith(('https://', '#')):
                self.assertTrue(Path(path).is_file(), path)
        with open('assets/heights.csv', newline='') as stream:
            rows = list(csv.DictReader(stream))
        for clip, start in [('lift', 272), ('sink', 608), ('landing', 353)]:
            subset = [r for r in rows if r['clip'] == clip]
            self.assertEqual([int(r['frame']) for r in subset], list(range(start, start+60)))
            for key in ('paper_mm', 'ground_mm'):
                value = np.median([float(r[key]) for r in subset])
                if clip != 'lift':  # Only the refit uses this interval now.
                    self.assertIn(f'{value:+.1f}'.replace('-', '−'), readme)
        sample = np.load('examples/boxing_refit.npz')
        np.testing.assert_array_equal(sample['frame'], np.arange(272, 332))
        self.assertEqual(sample['xy'].shape, (60, 1, 512, 2))
