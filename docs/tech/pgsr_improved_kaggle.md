# PGSR Kaggle pilot

Import `notebooks/kaggle/pgsr_improved_kaggle_run_all.ipynb` in Kaggle. Attach the prepared
dataset for the selected scene, enable **T4 GPU** and **Internet**, and choose **Save Version →
Save & Run All**. The notebook fetches its exact Git commit from the public repository. A private
mirror can use the Kaggle secret `GITHUB_TOKEN` with repository read access. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

| `SCENE` | Prepared Kaggle input | Train / val / test |
| --- | --- | ---: |
| `museum` | [vthkhnhhuyn/museum-prepared-video-v1](https://www.kaggle.com/datasets/vthkhnhhuyn/museum-prepared-video-v1) | 119 / 20 / 20 |
| `ignatius` | [vthkhnhhuyn/ignatius-prepared-video-comparison-v1](https://www.kaggle.com/datasets/vthkhnhhuyn/ignatius-prepared-video-comparison-v1) | 120 / 20 / 20 |

Both inputs are 1280×720 and use fixed transductive COLMAP poses. The archive, receipt, source
video, GPU/CASPAR solve, prepared camera and image artifacts, and frozen split are verified against
the code-pinned [scene manifest](../../configs/training/pgsr_kaggle_scenes.json). Attach the
previous saved notebook output for automatic continuation. The worker chooses the highest
published iteration for the same scene, variant, code commit, prepared inputs, and resolved
config. It verifies the checkpoint bytes and full optimizer, exposure, RNG, and sampler state
using restricted deserialization.

## Historical evidence

Museum B0 at 30,000 produced 15.3309 dB PSNR, 0.5137 SSIM, and 0.4015 LPIPS. Its validation
PSNR peaked at 15.8050 at step 10,000 and ended at 15.5497. The table joins the archived B0 PNG
pairs with prepared COLMAP support for the named hard views. Overlap is the maximum fraction of
that test view's qualified point IDs shared with a single train image. Luma is mean normalized
8-bit grayscale. Detail is the standard deviation of the 4-neighbor grayscale Laplacian.
[Museum B0 output](https://www.kaggle.com/code/vthkhnhhuyn/museum-original-3dgs-v1)

| Test image ID | PSNR | SSIM | LPIPS | Best train overlap | Reference / predicted luma | Reference / predicted detail |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 9.48 | 0.313 | 0.754 | 70.9% | 0.386 / 0.570 | 0.123 / 0.041 |
| 41 | 10.22 | 0.322 | 0.589 | 58.3% | 0.327 / 0.479 | 0.132 / 0.068 |
| 49 | 10.90 | 0.330 | 0.776 | 79.7% | 0.376 / 0.424 | 0.107 / 0.022 |
| 33 | 11.95 | 0.407 | 0.582 | 75.2% | 0.380 / 0.451 | 0.128 / 0.053 |
| 57 | 12.55 | 0.401 | 0.580 | 68.2% | 0.372 / 0.346 | 0.109 / 0.062 |
| 154 | 13.33 | 0.290 | 0.337 | 84.5% | 0.301 / 0.382 | 0.141 / 0.124 |

Views 65 and 41 mainly show excessive brightness and loss of detail. View 49 has the largest
LPIPS and a large loss of detail despite substantial train support. View 154 has the lowest
SSIM with substantial support. These observations establish rendering symptoms. Camera
exposure changes, pose errors and floaters remain unisolated causes. The historical test
images serve diagnosis only and supply no tuning or training input to Phase 05.

PGSR used the same density settings on both scenes. After deduplicating seven Museum
continuation rows by event and iteration, both runs recorded 144 ADC events and 14 train-view
trims. Museum accumulated +11.84M net Gaussians at ADC events and removed 7.07M at visibility
trims. Ignatius accumulated +4.50M and removed 1.89M respectively. Counts stabilized by
step 14,900 at 4.80M versus 2.65M. These aggregates identify the excess net growth. The logs
aggregate clone, split and native opacity/scale pruning in the same event. Museum stopped at
22,001/30,000 with 10.89 GiB peak reserved VRAM in the resumed segment. Ignatius had scores
at 22,001 (19.1963 dB PSNR, 0.7004 SSIM, 0.1937 LPIPS). Its B0 scores at 30,000 were
19.7247 dB, 0.7003, and 0.2063. The step mismatch makes this a descriptive comparison.
[Museum PGSR output](https://www.kaggle.com/code/vthkhnhhuyn/museum-pgsr-v1)
[Ignatius PGSR output](https://www.kaggle.com/code/vthkhnhhuyn/ignatius-pgsr-video-comparison-v1)

The historical PGSR notebook gated test rendering on full training success. The published
Museum mesh notebook had the prior result path and scene receipt hash unset and required
explicitly permitting partial checkpoints. Its retained log shows HTML conversion only.
The integrated mesh stage consumes the verified PLY derived from the selected checkpoint.
[Museum legacy TSDF notebook](https://www.kaggle.com/code/vthkhnhhuyn/museum-pgsr-mesh-v1)

## Experiment settings

- `b2_baseline` uses the frozen full-resolution B2 optimizer and losses. `ours_v0_full`
  and A0–A5 use the same optimizer, prepared frames, poses, split, seed and 30,000-step
  schedule. A0 keeps the exact B2 loss tensor and autograd graph. A1 uses uniform weights,
  A2 reprojection error, A3 error and track length, A4 also adds ray parallax, and A5
  deterministically shuffles A4 weights across point IDs.
- The cache retains observed, undistorted prepared pixels, positive axial depth, and
  residuals recomputed from prepared `K`, `Tcw`, and the sparse 3D point. It drops an entire
  duplicate-camera train track and requires at least two distinct eligible train views.
  Observed camera rays are rotated into world space before median pairwise angle
  calculation. The cache key covers prepared dataset ID, sparse files, camera and world
  transforms, and the exact split and selected train IDs. Confidence uses log track
  length (cap 10), Gaussian reprojection weighting (σ 2 prepared pixels), and squared
  sine of the median parallax capped at 90°. This is a fixed heuristic for the
  [Phase 05 proposal](../research/proposed_method.md#3-confidence-heuristic--proposed).
- For each training resolution, scale the prepared observed pixel and subtract half a
  pixel to address the rendered tensor centers. The guarded bilinear loss requires
  finite positive axial depths and renderer support at every contributing neighbor.
  It applies Huber (δ 0.1) to the log-depth difference with detached weights and
  normalizes by active weight. The maximum coefficient of 0.05 ramps from step 7,000
  to 9,000. The training log records the raw and weighted term, supported anchor
  pixels and samples, and mean predicted depth on anchor and other valid pixels.
  The inherited plane-depth and B2 equations are described in PGSR §IV, Eq. (1–15).
  The research overlaps prior sparse supervision in 3DGSR §4.3, DN-Splatter §4,
  GVGS §3.2, and CDGS §§3.1–3.2.
  [Project literature review](../research/literature_review.md)
  [CDGS](https://arxiv.org/html/2502.14684v1#S3)
- `pgsr_tuned` is a separate B2 pilot profile for the higher Museum density. It
  raises relative/absolute densification thresholds to 0.00028/0.00025 and opacity
  culling to 0.06, ends ADC at 12,000, caps net points at 2.8M with 20,000 absolute
  split candidates per event, and caps NCC samples at 32,768. Native transient
  allocations remain subject to the reserved VRAM guard. Frozen validation PSNR
  and SSIM are measured every 3,000 steps and at the segment's final checkpoint.
  The best-validation full-state checkpoint uses mean PSNR (earliest in ties)
  and is carried across continuations. [Tuned profile](../../configs/training/pgsr_tuned_v1.yaml)

## Session and evidence

The notebook sets an eight-hour wall-clock budget including bootstrap and reserves the last
45 minutes for publishing and downstream work. It checkpoints every 3,000 steps and at a
controlled stop, with separate training completion and stage status fields. A full held-out
PNG evaluation is attempted for every published checkpoint selected for export, including
`PARTIAL_SESSION_BUDGET`. The PNG scorer checks the B0 and PGSR SSIM implementations and
uses pinned AlexNet LPIPS weights. Exposure is disabled for validation and test. Attach the
saved output again to extend the 30,000-step schedule after a partial session.

Optional CUDA TSDF streams positive axial depth and Float32 color from frozen train cameras,
uses original monocular units and prepared world-to-camera poses, then reopens the triangle
PLY. All nondegenerate components are retained. If zero-area faces occur, the raw surface
is saved alongside the derived PLY. The declared preset uses voxel size 0.01, depth limit 5,
truncation of four voxels, and a 30,000-block cap. The receipt contains component, bounds,
surface area, watertightness and SHA-256 diagnostics. A requested mesh stage reports an explicit
budget skip or failure. A saved version can still contain a verified checkpoint and successful
stages. Geometry accuracy and surface scores require a qualified reference.
[Open3D tensor TSDF](https://www.open3d.org/docs/0.19.0/tutorial/t_reconstruction_system/integration.html)

The main files under `/kaggle/working/output` are `run_summary.json`, `environment.json`,
`runtime_policy.json`, `checkpoints/latest.json` and its full-state checkpoint,
`point_cloud/iteration_*/point_cloud.ply` and `validation.json`, `losses/`,
`evaluation/rendering_metrics*.json` and the paired PNGs, and `mesh/mesh_metrics.json`
with `mesh.ply` on successful extraction. Checkpoint and PLY SHA-256 digests identify
the exact model used for the reported evaluation.

### Training loss evidence

The live PGSR log prints raw and weighted loss terms every 100 steps and at the segment
stop. After training, the notebook prints the same phase-by-phase table it saves as
`losses/loss_report.txt`. The text and `loss_summary.json` show mean and last sampled
values for the total, RGB, flattening, single-view normal, multi-view geometry, NCC and
anchor losses. Selected L1, appearance L1 and `1 - SSIM` describe the RGB term. Anchor
and geometry coverage use the recorded observation counts. The resolved profile sets
the warm-up, densification, geometry and anchor-ramp boundaries. Reported step ranges
and means use the sampled rows. Missing measurements are marked `NOT RECORDED`.

`loss_history.csv` retains the sampled values and coefficients and `loss_curves.png`
plots the total and weighted terms. A successful checkpoint export limits the report
to its verified history. A failed checkpoint export with recorded losses produces a
`training-attempt` report with the training status and the last recorded step.

The local RTX 3050 smoke used 160×90 images, eight training views and a separate
28-step schedule. A forced budget stop after restoring step 14 published step 15
as `PARTIAL_SESSION_BUDGET` and scored 20 held-out PNG pairs. PLY reload matched the
reference RGB, depth and normals exactly in that run. The local Open3D wheel failed
the CUDA gate. The full T4 schedule and its TSDF output await a saved Kaggle run.

## Museum Kaggle version 1 failure

The first saved run used `ours_v0_full` and code commit
`e619d425595199e8b3ad8e06df224e44c2c89f41`. Its published outputs contain the
configuration, environment, and failure summary. [Museum notebook](https://www.kaggle.com/code/vthkhnhhuyn/pgsr-improved-museum)

| Stage | Version 1 outcome |
| --- | --- |
| Source, scene and CUDA | The pinned checkout, prepared Museum scene and Tesla T4 CUDA setup passed. |
| Training | The last recorded step was 7,000 with 2,206,263 Gaussians. At geometry activation in step 7,001, `valid_geometry` raised `TypeError: '>' not supported between instances of 'Tensor' and 'str'`. |
| Checkpoint publication | Verification reported `PGSR checkpoint optimization/data/source identity mismatch`. The saved version contains no checkpoint artifact. |
| RGB evaluation, loss report and TSDF | Skipped after checkpoint publication failed. |

The v1 console contains 70 loss samples from steps 100–7,000. At step 7,000 the total
was `0.087692596`, with weighted RGB `0.0876857415` and weighted flattening
`0.00000685457593`. The geometry, NCC and anchor terms were still inactive at that
sample. The console replay uses the displayed precision of each recorded value.

The runner used PyYAML to reload a JSON configuration. Its implicit resolver changed
`depth_epsilon` (`1e-06`), `normal_epsilon` and `ncc_variance_epsilon` (`1e-08`) from
numbers into strings. The typed configuration and the runner configuration therefore
had different fingerprints. Parsing the version 1 receipt as JSON reproduces its recorded
configuration digest. The worker now checks the fingerprint before training, and the runner
validates the tolerance types on entry. Checkpoint identity verification remains strict.

The notebook prints a status for each stage. `output/diagnostics/` contains stage JSON records
and streamed command logs with the failure message, traceback, exit code and recent subprocess
output when available. `run_summary.json` lists the failed and skipped stages. Training failure
receipts and the sampled attempt history are kept even if checkpoint verification fails.
Use the version suffix to retrieve the original worker log.

```powershell
& ./.tools/kaggle_control/Scripts/kaggle.exe kernels logs vthkhnhhuyn/pgsr-improved-museum/1
```
