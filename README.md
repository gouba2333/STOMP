# STOMP
**Selective Transfer of Motion Priors for Monocular and Multi-View Human Motion Capture**

[Paper](https://arxiv.org/abs/2612.41765) · [Run the demos](#run-the-demos) · [Ground constraints](#extension-to-known-ground) · [Comparisons](#where-the-ground-helps)

## Monocular capture with STOMP

Both examples use a single broadcast camera. The recording plays on the left. On the right, a virtual camera moves around the two reconstructed athletes.

**Boxing** · Full 30 s · [STOMP](previews/boxing_paper.mp4) · [With ground constraints](previews/boxing_ground.mp4) · [Source clip](examples/boxing.mp4)

[![Boxing with the original STOMP depth solver](assets/boxing.gif)](previews/boxing_paper.mp4)

**Badminton** · Full 22.7 s · [STOMP](previews/badminton_paper.mp4) · [With ground constraints](previews/badminton_ground.mp4) · [Source clip](examples/badminton.mp4)

[![Badminton with the original STOMP depth solver](assets/badminton.gif)](previews/badminton_paper.mp4)

## How STOMP works

A camera can show the angle of a knee clearly while leaving the athlete's distance from the camera uncertain. STOMP uses two signals from a frozen motion model to resolve that ambiguity while preserving the pose supported by the images.

![Paper teaser comparing visual fitting, the motion prior and STOMP](assets/teaser.png)

1. **Fit the body using foot support.** FlowHMR estimates when each heel and forefoot supports the body. The [surface fit](stomp/surface.py) penalizes movement of those regions during stance while matching image observations.
2. **Refine depth using pelvis motion.** Short-term displacements transport nearby pelvis estimates to the current frame. The [solver](stomp/transfer.py) takes their median depth and adjusts the root along the viewing ray. Pose stays fixed. In multi-view capture, complementary views limit the correction through their projected curvature.

![STOMP support-guided fitting and depth refinement](assets/method.png)

## Run the demos

Use Python 3.11 or 3.12. Run from the repository root. These commands work on a CPU without model downloads.

```sh
python -m pip install -r requirements.txt
python -m stomp.demo boxing
python -m stomp.demo badminton
```

The default `paper` path recomputes depth refinement from cached support-aware fits, camera geometry and aligned priors. SAM 3D Body and FlowHMR predictions are cached. The MP4s provide the synchronized source views. Both demos run at 30 Hz.

Each run exports `outputs/<sport>_<variant>.npz` with world joints `[T,2,24,3]` in metres (z up), axis-angle poses `[T,2,24,3]` in radians, root offsets, validity flags and frame rate. In boxing, the renderer holds the last pose through two short gaps. The exported motion keeps all twelve missing actor frames invalid and stores NaNs. Filter on `valid` before training.

### Boxing tracking

The [tracker](stomp/tracking.py) replays candidate selection and body checks from [cached observations](examples/boxing_tracking.npz). The demo reuses the existing body fits and recomputes paper depth on the retained segments. A classifier trained on the opposite half of the full round scores each detection as red, blue or other. An athlete needs a majority of votes. For consecutive frames, the tracker maximizes the sum of identity score, detection score and overlap between adjacent boxes (IoU).

We reject a body if fewer than 10% of visible samples land on its mask or the opponent receives at least 60% of combined mask hits. If two poses differ by less than 10% of box height on average, we keep the stronger mask match and discard ties. We use runs of at least 10 frames at 30 Hz. Missing body fits stay invalid.

## Extension to known ground

A foot can remain stationary while hovering above the floor. Support constrains its **velocity**. A measured or estimated ground plane also constrains its **height**. The following extension uses that extra information in the body fit.

**Boxing.** We estimate one floor for the entire round. For each athlete, we keep frames with a maximum support score above 0.4 and pool their lowest sole heights. The median gives the shared floor. The second fit starts from the prior-guided depth and increases the stance weight. It skips the final ray correction so that the fitted feet stay near the floor.

**Badminton.** Court calibration gives metric scale and the plane $z=0$. The archived court fit uses a 15 mm contact-height scale, a nonpenetration constraint and a ballistic center-of-mass trajectory during confirmed flights. A player can jump without being pulled back to the court.

### Boxing objective

Let $q_{tk}$ be the support weight of sole patch $k$ at frame $t$, and $h_{tk}$ its lowest vertex height relative to the floor, in metres. Each foot has a heel and a forefoot patch. With unit-threshold Huber loss $\rho$ and $[x]_+=\max(0,x)$, the [boxing fitter](stomp/surface.py) minimizes

$$
E = E_{\mathrm{base}} + 0.06 \cdot m \cdot E_{\mathrm{stance}} + \lambda_h E_h + \lambda_p E_p .
$$

$$
E_h = \frac{\sum_{t,k} q_{tk} \cdot \rho(h_{tk}/0.025)}{\max(1,\sum_{t,k}q_{tk})}
$$

$$
E_p = \frac{1}{T}\sum_t \rho\left(\frac{[-\min_k h_{tk}-0.005]_+}{0.015}\right).
$$

Here $E_{\mathrm{base}}$ collects the visual, pose, depth anchor and temporal terms. The stance multiplier $m$ (the `--multiplier` option) is 1 for the paper fit and 4 for the boxing extension, giving stance weights of 0.06 and 0.24. Support gates the height term. Penetration applies to every frame and allows 5 mm of tolerance.

| Option | Boxing setting | Effect |
| --- | ---: | --- |
| `--multiplier` | 4 | Multiplies the original stance velocity weight. Lower it if intentional footwork sticks. |
| `--height-weight` | 0.32 | Pulls supported sole patches toward the floor. Set to 0 to disable this term. |
| `--penetration-weight` | 0.32 | Penalizes the deepest sole point below the tolerance. |
| `--floor` | 0 | Sets the floor in metres in the released z-up coordinate system. |

### Try one weight change

The [refit example](stomp/tune.py) optimizes 60 frames of the red boxer using [cached 2D observations](examples/boxing_refit.npz). Install PyTorch and `smplx` and provide a licensed neutral SMPL model. Both runs use the same initialization, support multiplier, penetration penalty and 250 Adam steps.

```sh
python -m pip install torch smplx
python -m stomp.tune --model /path/to/SMPL_NEUTRAL.pkl --height-weight 0 --output outputs/off.npz
python -m stomp.tune --model /path/to/SMPL_NEUTRAL.pkl --height-weight 0.32 --output outputs/on.npz
```

In our CPU run, changing only the height weight reduced the median signed sole height from **+121.9 mm to +6.0 mm**. This small experiment uses a neutral shape and a local time window. The full videos below use the original fitted shapes and longer trajectories.

### Where the ground helps

Each clip shows **STOMP on the left** and **STOMP with ground constraints on the right**, with the same camera, scale and floor line.

| Boxing · blue · 20.27–22.27 s | Badminton · near player · 11.77–13.77 s |
| :---: | :---: |
| ![Blue boxer shifting weight with less floor penetration](assets/sink.gif) | ![Badminton player planting a foot at court level](assets/landing.gif) |
| **−123.0 → −7.8 mm** | **−30.7 → +0.5 mm** |

Values show the [median height of the lowest sole vertex](assets/heights.csv) over 60 frames. Negative values indicate penetration. These clips illustrate ground contact. Overall pose accuracy requires separate evaluation. Only the refit above isolates a single weight.

[Full boxing extension](previews/boxing_ground.mp4) · [Full badminton extension](previews/badminton_ground.mp4)

```sh
python -m stomp.demo boxing --variant ground
python -m stomp.demo badminton --variant ground
```

These commands export the archived sports fits. Use `stomp.tune` to run a new optimization. Adding `--render` to a demo copies its pre-rendered video to the output folder.

<details>
<summary>Render fresh meshes or use your own observations</summary>

With PyTorch, smplx and a licensed neutral SMPL model, build the shared CPU rasterizer on Linux and supply both paths.

```sh
cc -O3 -fPIC -shared stomp/draw.c -o draw.so -lm
python -m stomp.demo badminton --variant ground --model /path/to/SMPL_NEUTRAL.pkl --library ./draw.so
python -m unittest discover -s tests -v
```

Fresh renders use neutral shape, recovered rotations and pelvis positions. The original fitted body shapes and SMPL model files are excluded.

For a new sequence, supply mapped triangle indices, barycentric coordinates, undistorted observations, visibility, box diagonals and world-to-camera transforms to `surface.fit`. The [function docstring](stomp/surface.py) lists the tensor shapes. Use `transfer.evidence` for soft support, `transfer.align` for window orientation and `transfer.transfer` for the root solve. Keep each actor separate. Assign negative window IDs at gaps. A calibrated floor or `surface.shared_floor` can supply the optional height reference.

</details>

## Credits and license

[STOMP paper](https://arxiv.org/abs/2612.41765) · [MIT license for code](LICENSE)

The boxing clip spans 00:36–01:06 of the selected BoxingWeb round. Badminton uses TrackNetV2 Test match1, rally `1_09_07`. Footage, motion examples and paper figures are excluded from the software license. SAM 3, SAM 3D Body, FlowHMR and SMPL remain subject to their respective terms.
