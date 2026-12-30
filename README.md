# STOMP
**Selective Transfer of Motion Priors for Monocular and Multi-View Human Motion Capture**

[Paper](https://arxiv.org/abs/2612.41765) · [Run the demos](#run-the-demos) · [Ground constraints](#extension-to-known-ground) · [Comparisons](#where-the-ground-helps)

## Monocular capture with STOMP

Both examples use a single broadcast camera. The recording plays on the left. On the right, a virtual camera moves around the two reconstructed athletes.

**Boxing** · [Full 30 s reconstruction](previews/boxing_paper.mp4) · [Source clip](examples/boxing.mp4)

[![Boxing with the original STOMP depth solver](assets/boxing.gif)](previews/boxing_paper.mp4)

**Badminton** · [Full 22.7 s rally](previews/badminton_paper.mp4) · [Source clip](examples/badminton.mp4)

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

The default `paper` path recomputes depth refinement from cached support-aware fits, camera geometry and aligned priors. Tracking, SAM 3D Body inference and FlowHMR inference run upstream. The MP4s provide the synchronized source views. Both demos run at 30 Hz.

Each run exports `outputs/<sport>_<variant>.npz` with world joints `[T,2,24,3]` in metres (z up), axis-angle poses `[T,2,24,3]` in radians, root offsets, validity flags and frame rate. In boxing, the renderer holds the last pose through two short gaps. The exported motion keeps all ten missing actor frames invalid and stores NaNs. Filter on `valid` before training.

## Extension to known ground

A foot can remain stationary while hovering above the floor. Support constrains its **velocity**. A measured or estimated ground plane also constrains its **height**. The following extension uses that extra information in the body fit.

**Boxing.** We estimate one floor for the entire round. For each athlete, we keep frames with a maximum support score above 0.4 and pool their lowest sole heights. The median gives the shared floor. The second fit starts from the prior-guided depth and increases the stance weight. It skips the final ray correction so that the fitted feet stay near the floor.

**Badminton.** Court calibration gives metric scale and the plane $z=0$. The archived court fit uses a 15 mm contact-height scale, a nonpenetration constraint and a ballistic center-of-mass trajectory during confirmed flights. A player can jump without being pulled back to the court.

### Boxing objective

Let $q_{tk}$ be the support weight of sole patch $k$ at frame $t$, and $h_{tk}$ its lowest vertex height relative to the floor, in metres. Each foot has a heel and a forefoot patch. With unit-threshold Huber loss $\rho$ and $[x]_+=\max(0,x)$, the [boxing fitter](stomp/surface.py) minimizes

$$
E = E_{\mathrm{visual+temporal}} + 0.06\,m\,E_{\mathrm{stance}} + \lambda_h E_h + \lambda_p E_p .
$$

$$
E_h = \frac{\sum_{t,k} q_{tk}\,\rho(h_{tk}/0.025)}{\max(1,\sum_{t,k}q_{tk})}
$$

$$
E_p = \frac{1}{T}\sum_t \rho\left(\frac{[-\min_k h_{tk}-0.005]_+}{0.015}\right).
$$

Support gates the height term. Penetration applies to every frame and allows 5 mm of tolerance.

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

## Where the ground helps

**Left · STOMP** &nbsp;&nbsp; **Right · with ground constraints**

These selected two-second excerpts share the same frames, camera, scale and floor line. The values are medians of the lowest sole vertex across both feet over 60 frames. Positive means above the plane and negative means below it. Times are relative to each demo. [Per-frame measurements](assets/heights.csv)

**Boxing · red · 9.07–11.07 s** — The stance foot hovers above the ring. Median height changes from **+114.0 to +6.8 mm**.

![Red boxer, same footwork with and without the visible gap above the floor](assets/lift.gif)

**Boxing · blue · 20.27–22.27 s** — The feet cross below the floor as the boxer shifts weight. Median height changes from **−123.0 to −7.8 mm**.

![Blue boxer, reduced floor penetration](assets/sink.gif)

**Badminton · near player · 11.77–13.77 s** — The player plants a foot and pushes off. Median height changes from **−30.7 to +0.5 mm**.

![Badminton player planting a foot at court level](assets/landing.gif)

These comparisons show floor consistency in selected moments. They do not measure 3D pose accuracy against ground truth. The full pipelines also differ in initialization, fitting and cleanup. Only the small refit above isolates a single weight.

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
