"""SMPL mesh rendering with a shared z-buffer and orbiting camera."""
import ctypes as ct
from pathlib import Path
import shutil
import subprocess
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d

W, H = 896, 640
COLORS = [[63, 70, 211], [193, 117, 45]]  # BGR


def hold_last(x, valid):
    index = np.maximum.accumulate(np.where(valid, np.arange(len(valid))[:, None], -1), axis=0)
    out = x[index, np.arange(valid.shape[1])]
    out[index < 0] = np.nan
    return out


def camera_path(roots, boxing):
    pivot = gaussian_filter1d(roots.mean(1), 13, axis=0)
    pivot[:, 2] = .95
    n = len(roots)
    angle = np.arange(n) * (2*np.pi/n)
    if boxing:
        angle *= 1.5
    else:
        angle += .35
    tilt = np.deg2rad(17 if boxing else 20)
    right = np.stack([np.cos(angle), np.sin(angle), np.zeros(n)], 1)
    axis = np.stack([np.sin(angle)*np.cos(tilt), -np.cos(angle)*np.cos(tilt),
                     np.full(n, np.sin(tilt))], 1)
    rot = np.stack([right, -np.cross(axis, right), -axis], 1)
    eye = pivot + (7.5 if boxing else 15)*axis
    return eye, rot


def grid(roots, boxing):
    x, y = np.round(roots.mean((0, 1))[:2])
    lines = []
    if boxing:
        for i in np.arange(-9, 9.1, .5):
            lines.extend([[[x+i, y-9, 0], [x+i, y+9, 0]],
                          [[x-9, y+i, 0], [x+9, y+i, 0]]])
    else:
        for i in (0, .76, 4.72, 6.7, 8.68, 12.64, 13.4):
            lines.append([[0, i, 0], [6.1, i, 0]])
        for i in (0, .46, 5.64, 6.1):
            lines.append([[i, 0, 0], [i, 13.4, 0]])
        for lo, hi in ((0, 4.72), (8.68, 13.4)):
            lines.append([[3.05, lo, 0], [3.05, hi, 0]])
    return np.array(lines)


def project(cam, focal):
    return cam[..., :2] * focal / cam[..., 2:] + [W/2, H/2]


def draw_net(im, depth, eye, rot, focal):
    """Composite a translucent net against the two players' depth buffer."""
    x = np.linspace(0., 6.1, 97)
    top = 1.524 + .026*((x-3.05)/3.05)**2
    edge = np.column_stack([x, np.full_like(x, 6.7), top])
    bottom = edge - [0., 0., .76]
    upper, lower = [np.rint(project((p-eye) @ rot.T, focal)).astype(np.int32)
                    for p in (edge, bottom)]
    # The net lies on y=6.7. Intersect each covered camera ray with this
    # plane to keep foreground players opaque as the camera circles them.
    mask = np.zeros(im.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.vstack([upper, lower[::-1]])], 36, cv2.LINE_AA)
    for a, b in zip(upper[::2], lower[::2]):
        cv2.line(mask, a, b, 86, 1, cv2.LINE_AA)
    for fraction in np.linspace(.125, 1., 8):
        row = np.rint(upper + fraction*(lower-upper)).astype(np.int32)
        cv2.polylines(mask, [row], False, 93, 1, cv2.LINE_AA)
    cv2.polylines(mask, [upper], False, 235, 4, cv2.LINE_AA)
    v, u = np.nonzero(mask)
    dy = rot[2, 1] + ((u-W/2)*rot[0, 1] + (v-H/2)*rot[1, 1])/focal
    z = np.divide(6.7-eye[1], dy, out=np.full_like(dy, np.inf), where=abs(dy) > 1e-9)
    visible = (z > 0) & (z < depth[v, u])
    v, u = v[visible], u[visible]
    opacity = mask[v, u, None] / 255.
    im[v, u] = im[v, u]*(1-opacity) + np.array([91, 80, 67])*opacity

    # Draw individual hardware segments from far to near, including edge-on views.
    posts = []
    for side in (0., 6.1):
        ends = (np.array([[side, 6.7, 0], [side, 6.7, 1.55]])-eye) @ rot.T
        posts.append(ends)
    for ends in sorted(posts, key=lambda p: -p[0, 2]):
        a, b = np.rint(project(ends, focal)).astype(np.int32)
        width = max(3, round(.045*focal/ends[0, 2]))
        mask.fill(0)
        cv2.line(mask, a, b, 255, width, cv2.LINE_AA)
        cv2.ellipse(mask, a, (width+2, 2), 0, 0, 360, 255, -1, cv2.LINE_AA)
        v, u = np.nonzero(mask)
        t = np.clip((v-a[1])/min(-1, b[1]-a[1]), 0, 1)
        z = 1/((1-t)/ends[0, 2] + t/ends[1, 2])
        alpha = (mask[v, u]/255. * (z < depth[v, u]))[:, None]
        im[v, u] = im[v, u]*(1-alpha) + np.array([97, 82, 61])*alpha


def stage(mesh, faces, eye, rot, focal, lines, draw, boxing):
    im = np.full((H, W, 3), (246, 245, 241), np.uint8)
    for line in (lines-eye) @ rot.T:
        if np.min(line[:, 2]) < .1:
            a, b = line[np.argsort(line[:, 2])]
            if b[2] <= .1:
                continue
            line = np.stack([a+(b-a)*(.1-a[2])/(b[2]-a[2]), b])
        a, b = np.rint(project(line, focal)).astype(int)
        cv2.line(im, tuple(a), tuple(b), (220, 219, 213) if boxing else (184, 180, 166),
                 1 if boxing else 2, cv2.LINE_AA)
    depth = np.full(im.shape[:2], np.inf, np.float32)
    light = -.24*rot[0]-.70*rot[1]-.60*rot[2]
    light /= np.linalg.norm(light)
    for world in mesh:
        p = world.mean(0)
        p[2] = 0
        cam = (p-eye) @ rot.T
        center = project(cam, focal).astype(int)
        radius = max(3, int(focal*.39/cam[2]))
        cv2.ellipse(im, tuple(center), (radius, int(radius*.28)), 0, 0, 360,
                    (217, 216, 209), -1, cv2.LINE_AA)
    for world, color in zip(mesh, COLORS):
        cam = (world-eye) @ rot.T
        pixels = np.ascontiguousarray(np.c_[project(cam, focal), cam[:, 2]], np.float32)
        tri = world[faces]
        normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=1, keepdims=True))
        shade = np.ascontiguousarray(np.clip(.74+.5*(normal @ light), .44, 1.15)[:, None]*color, np.uint8)
        def ptr(a):
            return ct.c_void_p(a.ctypes.data)
        draw(ptr(im), ptr(depth), ptr(pixels), ptr(faces), len(faces), ptr(shade), W, H)
    if not boxing:
        draw_net(im, depth, eye, rot, focal)
    return im


def render(source, dest, joints, valid, fps, pose, model_path, library, beta=None):
    import smplx
    import torch
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = smplx.SMPL(model_path=str(model_path), gender='neutral')
    faces = np.ascontiguousarray(model.faces, np.int32)
    draw = ct.CDLL(str(Path(library).resolve())).draw
    draw.restype = None
    boxing = source.stem == 'boxing'
    roots = hold_last(joints[:, :, 0], valid)
    pose = hold_last(pose, valid)
    if beta is None:
        beta = np.zeros((*valid.shape, 10), np.float32)
    beta = hold_last(beta, valid)
    if not np.isfinite(roots).all():
        raise ValueError('Both tracks must start on a valid frame')
    eye, rot = camera_path(roots, boxing)
    lines = grid(roots, boxing)
    meshes = []
    for i in range(0, len(roots), 32):
        sl = slice(i, i+32)
        angles = torch.tensor(pose[sl].reshape(-1, 72), dtype=torch.float32)
        with torch.inference_mode():
            body = model(global_orient=angles[:, :3], body_pose=angles[:, 3:],
                         betas=torch.tensor(beta[sl].reshape(-1, 10), dtype=torch.float32))
            v = (body.vertices-body.joints[:, :1]).numpy().reshape(-1, 2, 6890, 3)
        meshes.append(v + roots[sl, :, None].astype('f'))
    meshes = np.concatenate(meshes)
    limits = []
    for pair, e, r in zip(meshes, eye, rot):
        cam = (pair.reshape(-1, 3)-e) @ r.T
        limits.append(np.min(np.array([W*.44, H*.435])*cam[:, 2:]/(abs(cam[:, :2])+.07)))
    focal = gaussian_filter1d(minimum_filter1d(limits, 35), 9)
    focal = np.minimum(focal, limits)
    crop_path = source.with_name(source.stem + '_crop.npy')
    offsets = np.load(crop_path) if crop_path.exists() else None
    cap = cv2.VideoCapture(str(source))
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
           '-s', f'{2*W}x{H}', '-r', str(fps), '-i', '-', '-vcodec', 'libx264',
           '-threads', '3', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', str(dest)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, mesh in enumerate(meshes):
            ok, im = cap.read()
            if not ok:
                raise ValueError(f'Missing source frame {i}')
            h, w = im.shape[:2]
            margin = max(0, round((w-h*W/H)/2))
            left = margin if offsets is None else int(np.clip(offsets[i], 0, 2*margin))
            crop = im[:, left:left+w-2*margin]
            source_view = cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA)
            view = stage(mesh, faces, eye[i], rot[i], focal[i], lines, draw, boxing)
            proc.stdin.write(np.hstack([source_view, view]).tobytes())
    cap.release()
    if proc.returncode:
        raise RuntimeError('Video encoding failed')
