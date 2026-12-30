import unittest
import numpy as np
from stomp.tracking import ownership, replay, select


class TrackingTests(unittest.TestCase):
    def test_release(self):
        with np.load('examples/boxing_tracking.npz') as data:
            keep = replay(data)
        np.testing.assert_array_equal(np.flatnonzero(~keep[:, 0]),
                                      np.r_[727:735, 798:802])
        self.assertTrue(keep[:, 1].all())
        for name in ('boxing', 'boxing_ground'):
            with np.load('examples/' + name + '.npz') as data:
                np.testing.assert_array_equal(np.isfinite(data['joints']).all((2, 3)), keep)

    def test_overlap_and_missing(self):
        frame = np.array([0, 1, 1, 3])
        boxes = np.array([[0, 0, 2, 2], [4, 0, 6, 2], [0, 0, 2, 2], [1, 0, 3, 2]])
        votes = np.array([[1., 0, 0], [.9, .1, 0], [.8, .2, 0], [.5, .5, 0]])
        chosen = select(frame, boxes, np.ones(4), votes, 4)
        np.testing.assert_array_equal(chosen[:, 0], [0, 2, -1, -1])
        self.assertTrue((chosen[:, 1] == -1).all())

    def test_ownership(self):
        def run(a, b, distance=1., length=10):
            mask = np.ones((length, 2), bool)
            return ownership(mask, np.tile([a, b], (length, 1, 1)),
                             mask.astype(float), np.full(length, distance))
        self.assertFalse(run([.4, .6], [.6, .4])[:, 0].any())
        self.assertTrue(run([.45, .55], [.6, .4]).all())
        self.assertFalse(run([.8, .2], [.8, .2], 0.).any())
        self.assertFalse(run([.8, .2], [.9, .1], length=9).any())
