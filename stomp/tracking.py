"""Simple two-athlete tracking for 30 Hz boxing. Row IDs refer to detections."""
import numpy as np


def identity_votes(features, frame, labels, n_frames):
    """Optional training on a full round. Requires scikit-learn.

    Use one row per detection, with upper/lower/full HSV histograms, box
    height and vertical center. Seed labels are red (0), blue (1), other (2)
    or unknown (-1). Use trusted tracks and label unmatched candidates as
    other only when both athletes are trusted. The demo caches these votes.
    """
    from sklearn.ensemble import ExtraTreesClassifier

    votes = np.empty((len(frame), 3))
    for predict in (frame < n_frames // 2, frame >= n_frames // 2):
        train = ~predict & (labels >= 0)
        if set(labels[train]) != {0, 1, 2}:
            raise ValueError("Each half needs seeds for both athletes and others")
        model = ExtraTreesClassifier(min_samples_leaf=4, random_state=431,
                                     class_weight="balanced", n_jobs=2)
        model.fit(features[train], labels[train])
        votes[predict] = model.predict_proba(features[predict])
    return votes


def _iou(box, others):
    edges = np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2])
    intersection = edges.clip(min=0).prod(axis=1)
    area = (box[2:] - box[:2]).prod() + (others[:, 2:] - others[:, :2]).prod(axis=1)
    return intersection / (area - intersection)


def select(frame, box, score, votes, n_frames):
    """Maximize identity + detection + adjacent IoU within each unbroken run."""
    if np.any(np.diff(frame) < 0) or np.any((frame < 0) | (frame >= n_frames)):
        raise ValueError("Expected ordered frame indices in the clip")
    if np.any(votes < 0) or not np.allclose(votes.sum(axis=1), 1):
        raise ValueError("Expected normalized identity votes")
    selected = np.full((n_frames, 2), -1, dtype=int)
    for actor in range(2):
        # A strict majority prevents both athletes from claiming the same box.
        pool = np.flatnonzero(votes[:, actor] > 0.5)
        for run in np.split(pool, np.flatnonzero(np.diff(frame[pool]) > 1) + 1):
            if not len(run):
                continue
            groups = np.split(run, np.flatnonzero(np.diff(frame[run])) + 1)
            back = []
            for i, rows in enumerate(groups):
                reward = votes[rows, actor] + score[rows]
                if i:
                    prev = box[groups[i-1]]
                    edges = cost + np.stack([_iou(box[j], prev) for j in rows])
                    back.append(edges.argmax(axis=1))
                    reward += edges.max(axis=1)
                cost = reward
            best = cost.argmax()
            for i in reversed(range(len(groups))):
                row = groups[i][best]
                selected[frame[row], actor] = row
                if i:
                    best = back[i-1][best]
    return selected


def ownership(available, coverage, visible, distance):
    """Check projected body ownership. All ratios use fractions, not pixels.

    coverage[t, actor] counts own and opponent mask hits as fractions of
    sampled body points. visible is the own-mask share of visible samples.
    distance is mean corresponding core joint separation / mean box height.
    """
    own, other = np.moveaxis(coverage, -1, 0)
    foreign = (other > 0) & (other >= 0.60 * (own + other))
    keep = available & (visible >= 0.10) & ~foreign
    duplicate = (distance < 0.10) & keep.all(axis=1)
    margin = own - other
    # When both fits describe one person, keep the stronger match. Drop ties.
    keep[duplicate] &= (margin > margin[:, ::-1])[duplicate]
    for track in keep.T:
        boundaries = np.flatnonzero(np.diff(np.r_[False, track, False]))
        for start, end in boundaries.reshape(-1, 2):
            if end - start < 10:  # one third of a second at 30 Hz
                track[start:end] = False
    return keep


def replay(cache):
    """Only use a cached body when it belongs to the selected detection."""
    selected = select(cache['frame'], cache['box'], cache['score'],
                      cache['votes'], len(cache['body_id']))
    available = (selected >= 0) & (selected == cache['body_id'])
    return ownership(available, cache['coverage'], cache['visible'], cache['distance'])
