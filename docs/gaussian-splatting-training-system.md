# OpenSplat: Cross-Platform Gaussian Splatting Training System

## Technical Documentation

---

## Table of Contents

1. [Overview](#overview)
2. [Foundational Papers and Lineage](#foundational-papers-and-lineage)
3. [Architecture Overview](#architecture-overview)
4. [Gaussian Scene Representation](#gaussian-scene-representation)
5. [Rendering Pipeline](#rendering-pipeline)
6. [Training Pipeline](#training-pipeline)
7. [Adaptive Density Control](#adaptive-density-control)
8. [Loss Functions](#loss-functions)
9. [Optimization Strategy](#optimization-strategy)
10. [Spherical Harmonics for View-Dependent Color](#spherical-harmonics-for-view-dependent-color)
11. [Cross-Platform GPU Abstraction](#cross-platform-gpu-abstraction)
12. [Input Pipeline and Data Formats](#input-pipeline-and-data-formats)
13. [Output Formats](#output-formats)
14. [Hyperparameter Reference](#hyperparameter-reference)

---

## Overview

OpenSplat is a cross-platform C++ implementation of 3D Gaussian Splatting for
real-time radiance field rendering. Given a set of posed images (from Structure-
from-Motion), it optimizes a collection of 3D Gaussian primitives to reconstruct
the scene. The resulting model can be rendered in real-time from novel viewpoints.

The system supports four GPU backends (NVIDIA CUDA, AMD HIP/ROCm, Apple Metal,
and CPU fallback) and five input formats (COLMAP, nerfstudio, OpenSfM, ODM,
OpenMVG). It is built on libtorch (PyTorch's C++ frontend) for tensor operations
and automatic differentiation, with custom GPU kernels for the
performance-critical rasterization stages.

**Core codebase lineage:** OpenSplat's methods are based on
[splatfacto](https://docs.nerf.studio/nerfology/methods/splat.html) from the
nerfstudio project. The GPU rasterization kernels are derived from
[gsplat](https://github.com/nerfstudio-project/gsplat), a high-performance CUDA
implementation of the differentiable Gaussian rasterizer.

---

## Foundational Papers and Lineage

### Primary Paper

**"3D Gaussian Splatting for Real-Time Radiance Field Rendering"**
Kerbl, Kopanas, Leimkuehler, Drettakis (SIGGRAPH 2023)

> This is the foundational paper for the entire system. OpenSplat implements the
> core algorithm described here: representing a scene as a collection of 3D
> Gaussians with learned position, covariance, opacity, and spherical harmonic
> color coefficients, optimized end-to-end through a differentiable tile-based
> rasterizer.

Concepts directly derived from this paper:
- Anisotropic 3D Gaussian primitives parameterized by mean, covariance (as
  scale + quaternion rotation), opacity, and spherical harmonic coefficients
  (`model.hpp:81-86`)
- Tile-based differentiable rasterization with alpha blending
  (`rasterize_gaussians.cpp`, `rasterizer/gsplat/forward.cu`)
- Adaptive density control via gradient-based splitting and duplication
  (`model.cpp:311-494`)
- Periodic opacity reset to allow recovery of dead Gaussians
  (`model.cpp:464-479`)
- Initialization from Structure-from-Motion sparse points
  (`model.hpp:34-56`)
- Combined L1 + D-SSIM loss function (`model.cpp:780-784`)
- Per-parameter Adam optimizers with separate learning rates
  (`model.cpp:58-69`)
- Exponential learning rate decay for position parameters
  (`optim_scheduler.cpp:4-7`)

### Rasterization Technique Papers

**"EWA Volume Splatting"**
Zwicker, Pfister, van Baar, Gross (IEEE Visualization 2001)

> The projection of 3D Gaussians to 2D screen space uses the Elliptical Weighted
> Average (EWA) splatting formulation. The 3D covariance matrix is projected to
> 2D via a local affine approximation using the Jacobian of the projective
> transformation. This is the mathematical foundation for the
> `project_gaussians` step.

Implemented in:
- `rasterizer/gsplat/forward.cu:381-447` (CUDA: Jacobian computation, 2D
  covariance projection)
- `rasterizer/gsplat-cpu/gsplat_cpu.cpp:48-131` (CPU equivalent)
- `rasterizer/gsplat-metal/gsplat_metal.metal` (Metal equivalent)

Key equations:
```
J = [[fx/z,    0,      -fx*x/z^2],
     [0,       fy/z,   -fy*y/z^2],
     [0,       0,       0       ]]

T = J * W    (where W is the view rotation matrix)
Sigma_2D = T * Sigma_3D * T^T
```

A small blur term (0.3) is added to the diagonal of the 2D covariance for
numerical stability, following the original 3DGS implementation.

**"EWA Splatting"**
Zwicker, Pfister, van Baar, Gross (IEEE TVCG 2002)

> The foundational EWA resampling framework for point-based rendering. The
> antialiasing filter and screen-space footprint computation used in the
> rasterizer follow this work.

### Tile-Based Rendering

**"Software Rasterization of 2 Billion Points in Real Time"**
Schutz, Krosl, Wimmer (PACMCGIT 2022) - conceptual influence

> While not directly cited, the tile-based GPU rasterization approach (dividing
> the image into 16x16 pixel tiles, binning Gaussians into tiles, and
> processing each tile with a thread block) follows the general paradigm of
> tile-based software rasterizers optimized for modern GPUs.

Configuration in `rasterizer/gsplat/config.h`:
```
BLOCK_X = 16, BLOCK_Y = 16, BLOCK_SIZE = 256
```

The tile-based pipeline:
1. Project Gaussians to 2D, compute bounding radius
   (`rasterizer/gsplat/forward.cu`)
2. Map each Gaussian to the tiles it overlaps
   (`rasterize_gaussians.cpp:10-37`)
3. Create 64-bit keys encoding (tile_id | depth) and sort
   (`rasterizer/gsplat/forward.cu:107-143`)
4. Rasterize per-tile with front-to-back alpha compositing
   (`rasterizer/gsplat/forward.cu:174-254`)

### Spherical Harmonics

**"An Efficient Representation for Irradiance Environment Maps"**
Ramamoorthi, Hanrahan (SIGGRAPH 2001)

> The use of spherical harmonics (SH) for compact representation of
> view-dependent appearance. The SH basis functions and coefficients used in
> OpenSplat follow standard real spherical harmonic conventions.

**"Precomputed Radiance Transfer for Real-Time Rendering in Dynamic, Low-Frequency Lighting Environments"**
Sloan, Kautz, Snyder (SIGGRAPH 2002)

> Foundational work on using SH for encoding radiance in real-time rendering.
> The progressive SH degree schedule used during training (starting with degree
> 0 and increasing) is a training strategy from the 3DGS paper that leverages
> the coarse-to-fine nature of SH bands.

Implemented in:
- `rasterizer/gsplat/sh.cuh` (GPU kernel with degrees 0-4)
- `spherical_harmonics.cpp` (CPU wrapper, RGB-to-SH conversion)

SH constants:
```
C0 = 0.28209479177387814   // 1 / (2 * sqrt(pi))     -- degree 0
C1 = 0.4886025119029199    // sqrt(3 / (4*pi))        -- degree 1
C2 = [5 coefficients]                                  -- degree 2
C3 = [7 coefficients]                                  -- degree 3
```

Number of basis functions per degree: 1, 4, 9, 16, 25

### Structural Similarity (SSIM) Loss

**"Image Quality Assessment: From Error Visibility to Structural Similarity"**
Wang, Bovik, Sheikh, Simoncelli (IEEE TIP 2004)

> The SSIM metric used as part of the training loss. OpenSplat uses a
> Gaussian-windowed SSIM implementation (window size 11, sigma 1.5) following
> the pytorch-ssim package by Po-Hsun Su.

Implemented in `ssim.cpp:8-32`:
```
SSIM(x,y) = ((2*mu_x*mu_y + C1) * (2*sigma_xy + C2)) /
            ((mu_x^2 + mu_y^2 + C1) * (sigma_x^2 + sigma_y^2 + C2))

C1 = 0.01^2 = 0.0001
C2 = 0.03^2 = 0.0009
```

### Adam Optimizer

**"Adam: A Method for Stochastic Optimization"**
Kingma, Ba (ICLR 2015)

> The Adam optimizer is used for all Gaussian parameters. The 3DGS paper
> specifically uses per-parameter-group Adam instances with different learning
> rates, which OpenSplat faithfully replicates.

### Quaternion Rotation Representation

**"Uniform Random Rotations"**
Shoemake (Graphics Gems III, 1992)

> The random quaternion initialization uses Shoemake's method for generating
> uniformly distributed unit quaternions from three uniform random variables.

Implemented in `model.cpp:23-33`:
```cpp
q = [sqrt(1-u)*sin(2*pi*v), sqrt(1-u)*cos(2*pi*v),
     sqrt(u)*sin(2*pi*w), sqrt(u)*cos(2*pi*w)]
```

### Progressive Training

**"Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields"**
Barron, Mildenhall, Verbin, Hedman, Pratul (CVPR 2022)

> The coarse-to-fine resolution scheduling strategy (starting training at low
> resolution and progressively increasing) is influenced by multi-scale
> training approaches from NeRF literature. The specific implementation of
> doubling resolution every N steps comes from nerfstudio's splatfacto.

Implemented in `model.cpp:249-251`:
```cpp
int Model::getDownscaleFactor(int step){
    return pow(2, max(numDownscales - step / resolutionSchedule, 0));
}
```

Default schedule: start at 4x downscale, double every 3000 steps.

### Differentiable Rasterization (gsplat)

**"gsplat: An Open-Source Library for Gaussian Splatting"**
Ye et al. (2024)

> The GPU rasterization kernels are derived from the gsplat library, which
> provides a high-performance implementation of the differentiable Gaussian
> rasterizer. gsplat reimplements and extends the original diff-gaussian-
> rasterization CUDA code from the 3DGS paper with improved memory efficiency
> and additional features.

Source: `rasterizer/gsplat/` directory, modified from
https://github.com/nerfstudio-project/gsplat

### Splatfacto (nerfstudio)

**nerfstudio: A Modular Framework for Neural Radiance Field Development**
Tancik, Weber, Ng, Li, Yi, et al. (SIGGRAPH 2023)

> OpenSplat's training methodology and hyperparameter choices are directly
> based on nerfstudio's splatfacto implementation. This includes the specific
> learning rates, densification thresholds, opacity reset schedule, and
> progressive SH degree increase strategy.

---

## Architecture Overview

```
                    +---------------------------+
                    |     opensplat.cpp          |
                    |   (CLI + Training Loop)    |
                    +---------------------------+
                               |
              +----------------+----------------+
              |                                 |
    +---------v---------+            +----------v----------+
    |    InputData       |            |       Model          |
    | (input_data.hpp)   |            |    (model.hpp)       |
    +--------------------+            +----------------------+
    | cameras[]          |            | means, scales, quats |
    | points.xyz/rgb     |            | featuresDc/Rest      |
    | scale, translation |            | opacities            |
    +--------+-----------+            | Adam optimizers x6   |
             |                        +----+-----+-----+----+
    +--------+--------+                    |     |     |
    |  Format Loaders  |                   |     |     |
    | colmap.cpp       |           forward()|    |     | afterTrain()
    | nerfstudio.cpp   |                   |     |     |
    | opensfm.cpp      |                   v     |     v
    | openmvg.cpp      |    +--------------+     |   Densification
    +------------------+    |ProjectGaussians|   |   Pruning
                            |  3D -> 2D      |   |   Opacity Reset
                            +-------+--------+   |
                                    |             |
                            +-------v--------+    |
                            |SphericalHarmonics|  |
                            |  View-dep color |   |
                            +-------+--------+    |
                                    |             |
                            +-------v---------+   |
                            |RasterizeGaussians|  |
                            | Tile-based       |  |
                            | alpha blending   |  |
                            +-------+---------+   |
                                    |             |
                            +-------v--------+    |
                            |   RGB Output   +----+
                            | + L1/SSIM Loss |
                            +----------------+
```

### Backend Dispatch

The system dispatches to platform-specific kernels via compile-time flags:

```
gsplat.hpp
  ├── USE_CUDA  → rasterizer/gsplat/bindings.h      (NVIDIA)
  ├── USE_HIP   → rasterizer/gsplat/bindings.h      (AMD, shared source)
  ├── USE_MPS   → rasterizer/gsplat-metal/bindings.h (Apple)
  └── (default) → rasterizer/gsplat-cpu/bindings.h   (CPU fallback)
```

---

## Gaussian Scene Representation

Each Gaussian primitive is parameterized by six learnable attribute groups:

| Attribute | Shape | Storage Space | Description |
|-----------|-------|---------------|-------------|
| `means` | (N, 3) | Linear | 3D position (world coordinates) |
| `scales` | (N, 3) | Log-space | Anisotropic scale per axis |
| `quats` | (N, 4) | Quaternion | Rotation (normalized before use) |
| `featuresDc` | (N, 3) | SH coefficient | DC (degree-0) spherical harmonic color |
| `featuresRest` | (N, K, 3) | SH coefficient | Higher-order SH coefficients |
| `opacities` | (N, 1) | Logit-space | Per-Gaussian opacity |

Where N is the number of Gaussians and K = (degree+1)^2 - 1.

### 3D Covariance Decomposition

Rather than storing the full 3x3 covariance matrix (which must be positive
semi-definite), the system uses the factored representation from the original
3DGS paper:

```
Sigma = R * S * S^T * R^T
```

Where:
- `R` is a 3x3 rotation matrix derived from the unit quaternion
- `S` is a 3x3 diagonal scale matrix: `diag(exp(s_x), exp(s_y), exp(s_z))`

This decomposition guarantees positive semi-definiteness by construction and
provides a natural parameterization for gradient-based optimization.

**Paper reference:** This factored covariance representation is from "3D
Gaussian Splatting for Real-Time Radiance Field Rendering" (Kerbl et al. 2023),
Section 4.

### Initialization from SfM Points

The Gaussians are initialized from the sparse point cloud produced by
Structure-from-Motion (`model.hpp:34-56`):

1. **Positions** (`means`): Directly from SfM point coordinates
2. **Scales** (`scales`): Computed from KD-tree nearest-neighbor distances,
   providing an initial estimate of local point density. Each Gaussian's
   initial scale is set to the mean distance to its 3 nearest neighbors
   (isotropic, replicated across 3 axes), stored in log-space.
3. **Rotations** (`quats`): Random unit quaternions via Shoemake's method
4. **Colors** (`featuresDc`): SfM point RGB colors converted to the 0th SH
   coefficient: `sh0 = (rgb - 0.5) / C0` where `C0 = 1/(2*sqrt(pi))`
5. **Higher SH** (`featuresRest`): Initialized to zero (view-independent at
   start)
6. **Opacity** (`opacities`): All initialized to `logit(0.1)` (low initial
   opacity, following the original paper)

The scene is auto-scaled and centered using the camera positions
(`tensor_math.cpp:30-44`), translating the centroid to the origin and scaling
so all cameras fit within [-1, 1].

---

## Rendering Pipeline

The forward rendering pass (`model.cpp:83-225`) proceeds in three stages:

### Stage 1: Gaussian Projection (3D to 2D)

**Files:** `project_gaussians.cpp`, `rasterizer/gsplat/forward.cu:381-447`

Each 3D Gaussian is projected to a 2D screen-space ellipse:

1. **Prepare parameters:**
   - Normalize quaternions: `q / ||q||`
   - Exponentiate scales: `exp(s)`

2. **View transformation:**
   - Construct world-to-camera matrix from the camera's `camToWorld` pose
   - Apply OpenGL/gsplat coordinate convention flip (negate Y and Z)

3. **Project center:**
   - Transform Gaussian mean to camera space
   - Apply perspective projection to get 2D pixel coordinates (`xys`)
   - Record depth for sorting

4. **Project covariance (EWA approximation):**
   - Construct 3D covariance: `Sigma_3D = R * S * S^T * R^T`
   - Compute Jacobian of the perspective projection at the Gaussian center
   - Project: `Sigma_2D = J * W * Sigma_3D * W^T * J^T`
   - Add anti-aliasing blur: `Sigma_2D[0,0] += 0.3; Sigma_2D[1,1] += 0.3`

5. **Compute conic and radius:**
   - Invert 2D covariance to get the conic matrix (for efficient per-pixel
     evaluation)
   - Compute rendering radius as `ceil(3 * sqrt(max_eigenvalue))` (3-sigma
     boundary)

6. **View frustum culling:**
   - Discard Gaussians behind the camera (`z <= clip_thresh`)
   - Discard Gaussians with degenerate covariance (`det <= 0`)

### Stage 2: Spherical Harmonics Evaluation

**Files:** `spherical_harmonics.cpp`, `rasterizer/gsplat/sh.cuh`

View-dependent RGB color is computed for each Gaussian:

1. Compute view direction: `d = normalize(mean - camera_position)`
2. Evaluate SH basis functions at the view direction up to the current degree
3. Multiply SH coefficients by basis values and sum across bands
4. Clamp: `rgb = max(sh_output + 0.5, 0)`

The SH degree is increased progressively during training:
```
degree_to_use = min(step / sh_degree_interval, max_sh_degree)
```

This coarse-to-fine color strategy allows the DC (constant) component to
converge first before introducing view-dependent effects.

### Stage 3: Tile-Based Rasterization

**Files:** `rasterize_gaussians.cpp`, `rasterizer/gsplat/forward.cu:174-254`

The final image is composited via front-to-back alpha blending within 16x16
pixel tiles:

1. **Tile assignment:** Each projected Gaussian is assigned to all tiles it
   overlaps based on its 2D bounding radius.

2. **Depth sorting:** Gaussians within each tile are sorted by depth using
   64-bit keys: `key = (tile_id << 32) | depth_as_int`.

3. **Per-pixel compositing:** For each pixel in each tile:
   ```
   For each Gaussian g (front to back):
       delta = pixel_pos - gaussian_center
       sigma = 0.5 * (delta^T * conic * delta)
       alpha = min(0.999, opacity * exp(-sigma))
       if alpha < 1/255: skip
       color += alpha * T * gaussian_rgb
       T *= (1 - alpha)
       if T < 1e-4: break  (early termination)
   color += T * background  (remaining transmittance)
   ```

4. **Shared memory optimization (GPU):** Gaussian data is loaded into shared
   memory in batches, allowing all pixel threads in a tile to reuse the same
   Gaussian data, reducing global memory bandwidth.

### Backward Pass

The backward pass reverses the compositing order, using the chain rule to
propagate gradients from pixel colors back through:
- Opacity and RGB of each Gaussian (→ SH coefficients)
- 2D conic matrix (→ 3D covariance → scales and quaternions)
- 2D position (→ 3D mean)

The reverse accumulation uses stored transmittance values and reconstructs the
forward state, avoiding the need to store per-Gaussian-per-pixel intermediate
values.

**Paper reference:** The differentiable rasterization and its backward pass
follow the formulation in "3D Gaussian Splatting for Real-Time Radiance Field
Rendering" (Kerbl et al. 2023), with implementation from the gsplat library.

---

## Training Pipeline

The training loop (`opensplat.cpp:151-196`) follows a standard stochastic
optimization pattern:

```
For step = 1 to num_iters:
    1. Sample a random training camera
    2. Zero all optimizer gradients
    3. Forward pass: render the scene from the sampled camera
    4. Compute loss between rendered and ground-truth image
    5. Backward pass: compute gradients via autograd
    6. Optimizer step: update all Gaussian parameters
    7. Learning rate scheduler step (position LR decay)
    8. After-train processing:
       a. Accumulate position gradients for densification
       b. Every refine_every steps: split/duplicate/prune Gaussians
       c. Periodically reset opacities
```

### Resolution Schedule

Training starts at reduced resolution and progressively increases
(`model.cpp:249-251`):

```
downscale_factor(step) = 2^max(num_downscales - step/resolution_schedule, 0)
```

With defaults (`num_downscales=2`, `resolution_schedule=3000`):
- Steps 1-2999: 4x downscale
- Steps 3000-5999: 2x downscale
- Steps 6000+: Full resolution

This coarse-to-fine approach stabilizes early training and reduces computation
cost. It is a strategy adopted from nerfstudio's splatfacto.

---

## Adaptive Density Control

The adaptive density control system (`model.cpp:311-494`) dynamically adjusts
the number of Gaussians during training. This is one of the key contributions
of the original 3DGS paper.

### Gradient Accumulation

Between refinement steps, the system accumulates the L2 norm of the
positional gradients (`xys.grad`) for each visible Gaussian
(`model.cpp:320-327`):

```cpp
xysGradNorm += ||grad(xys)||_2   (per visible Gaussian)
visCounts += 1                    (visibility counter)
```

The average gradient magnitude serves as a proxy for reconstruction error at
each Gaussian's location.

### Densification (Splitting and Duplication)

Every `refine_every` steps (default: 100), after a warmup period (default: 500
steps), Gaussians with high average positional gradients are densified:

**Splitting** (for large Gaussians, `model.cpp:350-376`):
- Condition: `max(exp(scales)) > densify_size_thresh` AND `avg_grad > thresh`
- Additionally, Gaussians taking up too much screen space are split:
  `max_2d_size > split_screen_size` (before `stop_screen_size_at` steps)
- Action: Replace with 2 new Gaussians, each:
  - Sampled around the parent's position (along its principal axes)
  - Scale divided by 1.6 (in linear space, subtracted in log-space)
  - Other attributes copied from parent

**Duplication** (for small Gaussians, `model.cpp:377-385`):
- Condition: `max(exp(scales)) <= densify_size_thresh` AND `avg_grad > thresh`
- Action: Create an identical copy of the Gaussian

**Paper reference:** The split/clone densification strategy, including the
gradient-based triggering and the scale-dependent behavior, is from "3D
Gaussian Splatting for Real-Time Radiance Field Rendering" (Kerbl et al. 2023),
Section 5.2.

### Pruning (Culling)

After densification, low-quality Gaussians are removed (`model.cpp:425-462`):

1. **Low opacity:** `sigmoid(opacity) < 0.1` (nearly transparent)
2. **Original split parents:** The parent Gaussians from splitting are removed
   (replaced by their children)
3. **Oversized Gaussians** (after `reset_alpha_every` refinements):
   - World-space scale: `max(exp(scales)) > 0.5`
   - Screen-space size: `max_2d_size > 0.15` (15% of screen)

### Opacity Reset

Every `reset_alpha_every * refine_every` steps (default: every 3000 steps),
all opacities are clamped to `logit(0.2)` and the Adam optimizer state for
opacities is reset to zero (`model.cpp:464-479`).

This mechanism from the original 3DGS paper prevents Gaussians from becoming
permanently "stuck" at high opacity when they should be transparent, giving the
optimization a chance to re-evaluate each Gaussian's contribution.

### Optimizer State Management

When Gaussians are added or removed, their Adam optimizer states (first and
second moment estimates) must be consistently updated:

- **Addition** (`addToOptimizer`, `model.cpp:253-287`): New Gaussians receive
  zero-initialized optimizer states
- **Removal** (`removeFromOptimizer`, `model.cpp:289-309`): States for removed
  Gaussians are deleted from the optimizer

---

## Loss Functions

### Combined L1 + D-SSIM Loss

The main training loss (`model.cpp:780-784`):

```
L = (1 - w_ssim) * L1(rendered, gt) + w_ssim * (1 - SSIM(rendered, gt))
```

Default: `w_ssim = 0.2`, yielding `0.8 * L1 + 0.2 * D-SSIM`.

**Paper reference:** This specific loss combination and default weighting is
from "3D Gaussian Splatting for Real-Time Radiance Field Rendering" (Kerbl et
al. 2023), Section 5.

### L1 Loss

Mean absolute error (`model.cpp:54-56`):
```
L1 = mean(|rendered - ground_truth|)
```

The L1 loss provides per-pixel error signal and is more robust to outliers than
L2 (MSE) loss.

### SSIM Loss

Structural Similarity Index (`ssim.cpp`), ported from
[pytorch-ssim](https://github.com/Po-Hsun-Su/pytorch-ssim):

- Window size: 11x11 pixels
- Gaussian kernel sigma: 1.5
- Constants: C1 = 0.01^2, C2 = 0.03^2
- Computed per-channel with group convolutions

The D-SSIM term (1 - SSIM) captures perceptual quality aspects that pixel-wise
losses miss, including luminance, contrast, and structural consistency.

**Paper reference:** "Image Quality Assessment: From Error Visibility to
Structural Similarity" (Wang et al. 2004)

### PSNR Metric

Peak Signal-to-Noise Ratio is computed for monitoring (`model.cpp:49-52`) but
not used in the training loss:
```
PSNR = 10 * log10(1 / MSE)
```

---

## Optimization Strategy

### Per-Parameter Adam Optimizers

Each Gaussian attribute group has its own Adam optimizer instance with a
dedicated learning rate (`model.cpp:58-69`):

| Parameter | Learning Rate | Notes |
|-----------|--------------|-------|
| `means` | 1.6e-4 → 1.6e-6 | Exponential decay over training |
| `scales` | 5.0e-3 | Fixed |
| `quats` | 1.0e-3 | Fixed |
| `featuresDc` | 2.5e-3 | Fixed; DC color component |
| `featuresRest` | 1.25e-4 | Fixed; higher SH bands (20x smaller than DC) |
| `opacities` | 5.0e-2 | Fixed; highest LR for rapid convergence |

**Paper reference:** The separate learning rates per parameter group, and the
specific values, follow "3D Gaussian Splatting for Real-Time Radiance Field
Rendering" (Kerbl et al. 2023), Table 4.

### Position Learning Rate Schedule

The learning rate for means follows an exponential decay
(`optim_scheduler.cpp:4-7`):

```
t = clamp(step / max_steps, 0, 1)
lr(t) = exp(log(lr_init) * (1 - t) + log(lr_final) * t)
```

This interpolates in log-space between:
- Initial: 1.6e-4
- Final: 1.6e-6 (100x reduction)

The decay prevents large positional changes in later training stages when
fine detail is being optimized.

**Paper reference:** Exponential position LR decay is from the original 3DGS
paper, also used in nerfstudio's splatfacto.

### Training Progression Timeline

With default hyperparameters (30,000 iterations):

| Step Range | Events |
|------------|--------|
| 1-499 | Warmup: no densification, 4x downscale, SH degree 0 |
| 500 | First densification eligible |
| 1000 | SH degree increases to 1 |
| 2000 | SH degree increases to 2 |
| 3000 | Resolution doubles to 2x; SH degree increases to 3 |
| 3000 | First opacity reset (at step `reset_alpha_every * refine_every`) |
| 4000 | Screen-size based splitting stops |
| 6000 | Resolution reaches full; second opacity reset |
| 15000 | Densification stops (`stop_split_at = max_steps / 2`) |
| 15000-30000 | Fine-tuning only (no structural changes) |
| 30000 | Training complete; save output |

---

## Spherical Harmonics for View-Dependent Color

### Representation

Each Gaussian stores spherical harmonic coefficients for view-dependent
appearance:

- **Degree 0** (1 coefficient per channel): Constant/diffuse color. Stored
  in `featuresDc` with shape (N, 3).
- **Degrees 1-3** (3, 5, 7 additional coefficients per channel): View-
  dependent color variations. Stored in `featuresRest` with shape
  (N, K, 3) where K = (degree+1)^2 - 1.

Total coefficients per Gaussian at degree 3: 16 bases x 3 channels = 48 floats.

### Evaluation

Given a view direction `d = (x, y, z)`, the color is computed by evaluating
the SH basis functions (`rasterizer/gsplat/sh.cuh:52-124`):

```
Degree 0: Y_0 = C0                            (constant)
Degree 1: Y_1 = C1 * y,  Y_2 = C1 * z,  Y_3 = C1 * x
Degree 2: Y_4..Y_8 (quadratic in x,y,z)
Degree 3: Y_9..Y_15 (cubic in x,y,z)
```

The final color is `sum(coeff_i * Y_i) + 0.5`, clamped to [0, inf).

### Progressive Degree Schedule

The SH degree is increased during training (`model.cpp:178`):
```
degrees_to_use = min(step / sh_degree_interval, max_sh_degree)
```

With defaults: degree 0 for steps 0-999, degree 1 for 1000-1999, degree 2 for
2000-2999, degree 3 for 3000+.

This ensures the base color converges before view-dependent effects are
introduced, improving training stability.

**Paper reference:** Progressive SH degree increase is from "3D Gaussian
Splatting for Real-Time Radiance Field Rendering" (Kerbl et al. 2023).

---

## Cross-Platform GPU Abstraction

OpenSplat provides four rasterization backends sharing the same mathematical
operations but with platform-specific implementations:

### CUDA / HIP (NVIDIA / AMD)

**Directory:** `rasterizer/gsplat/`

The CUDA backend uses cooperative thread groups for efficient parallel
rasterization:
- Forward projection: one thread per Gaussian
- Tile rasterization: one thread block (256 threads) per 16x16 tile
- Backward pass: reverse iteration with warp-level reductions
- Shared memory for batching Gaussian data across pixel threads

The HIP backend shares the same source code as CUDA (HIP provides CUDA API
compatibility for AMD GPUs), enabled via the `USE_HIP` compile flag.

Key files:
- `forward.cu` / `forward.cuh`: Projection and rasterization forward kernels
- `backward.cu` / `backward.cuh`: Gradient computation kernels
- `bindings.cu` / `bindings.h`: PyTorch tensor interface
- `sh.cuh`: Spherical harmonics evaluation
- `helpers.cuh`: Matrix math, quaternion conversion, EWA projection

### Metal (Apple)

**Directory:** `rasterizer/gsplat-metal/`

The Metal backend reimplements all GPU kernels using Apple's Metal Shading
Language:
- `gsplat_metal.metal`: Compute shaders for projection, rasterization, SH
  evaluation, and backward passes
- `gsplat_metal.mm`: Objective-C++ host code for dispatching Metal compute
  pipelines and managing GPU buffers

The Metal implementation uses Metal's `threadgroup` memory (equivalent to
CUDA shared memory) and `simdgroup` operations for efficient parallel
reduction.

### CPU Fallback

**Directory:** `rasterizer/gsplat-cpu/`

The CPU backend (`gsplat_cpu.cpp`) provides a reference implementation using
pure PyTorch tensor operations:
- No tile-based parallelism (simple depth-sorted iteration)
- Standard `std::sort` for depth ordering
- Sequential per-pixel compositing
- Direct (non-atomic) gradient accumulation

The CPU path is approximately 100x slower than GPU but enables running on
any system with libtorch.

### Abstraction Layer

The `gsplat.hpp` header provides compile-time dispatch:

```cpp
#if defined(USE_HIP) || defined(USE_CUDA)
#include <gsplat/bindings.h>        // GPU kernels
#endif
#if defined(USE_MPS)
#include <gsplat-metal/bindings.h>  // Metal kernels
#endif
#include <gsplat-cpu/bindings.h>    // Always available
```

Runtime dispatch in `model.cpp:123-220` selects between GPU and CPU code
paths based on the device type.

---

## Input Pipeline and Data Formats

### Supported Formats

OpenSplat auto-detects the input format by probing for characteristic files
(`input_data.cpp:15-32`):

| Format | Detection | Camera Data | Point Cloud |
|--------|-----------|-------------|-------------|
| **nerfstudio** | `transforms.json` | Per-frame intrinsics + poses in JSON | Optional `points3d.ply` |
| **COLMAP** | `sparse/` or `cameras.bin` | Binary camera models + image poses | `points3D.bin` |
| **OpenSfM** | `reconstruction.json` | JSON reconstruction with normalized intrinsics | From reconstruction |
| **ODM** | `opensfm/reconstruction.json` | Via OpenSfM compatibility | Via OpenSfM |
| **OpenMVG** | `sfm_data.json` | JSON with polymorphic camera models | `colorized.ply` |

### Camera Models

The system supports multiple pinhole camera models with optional distortion
(`input_data.hpp:11-46`):

- **SimplePinhole**: Single focal length (fx = fy), principal point
- **Pinhole**: Separate fx, fy, principal point
- **SimpleRadial**: Pinhole + radial distortion k1
- **OpenCV**: Pinhole + radial (k1, k2, k3) and tangential (p1, p2) distortion

Distorted images are undistorted at load time using OpenCV's `undistort()`
with `getOptimalNewCameraMatrix()` (`input_data.cpp:71-81`).

### Coordinate System Handling

- Camera poses are stored as 4x4 camera-to-world matrices
- COLMAP and OpenSfM use OpenCV conventions; these are converted to OpenGL
  conventions (Y and Z axes flipped) for rendering
- The entire scene is auto-centered and auto-scaled based on camera positions
  (`tensor_math.cpp:30-44`)
- The `--keep-crs` flag preserves the original coordinate system in outputs

### Image Loading

Images are loaded on-demand with parallel processing
(`opensplat.cpp:124-126`):
1. Read via OpenCV (`imreadRGB`)
2. Rescale intrinsics if image dimensions don't match metadata
3. Apply user-specified downscale factor
4. Undistort if distortion parameters are present
5. Crop to valid ROI after undistortion
6. Convert to float tensor in [0, 1] range, shape (H, W, 3)
7. Cache image pyramids for multi-resolution training

---

## Output Formats

### PLY Format (`.ply`)

The standard output format (`model.cpp:505-562`), compatible with the original
3DGS ecosystem and most viewers/editors:

```
Header:
  format binary_little_endian 1.0
  comment Generated by opensplat at iteration N

Per-vertex properties:
  x, y, z          -- position (float x3)
  nx, ny, nz       -- normals (zeros, placeholder) (float x3)
  f_dc_0..2        -- DC spherical harmonic coefficients (float x3)
  f_rest_0..N      -- higher-order SH coefficients (float x N)
  opacity          -- opacity in logit space (float)
  scale_0..2       -- scale in log space (float x3)
  rot_0..3         -- quaternion rotation (float x4)
```

### Splat Format (`.splat`)

A compact binary format for web-based viewers (`model.cpp:564-598`):

```
Per-splat (32 bytes):
  position         -- float x3 (12 bytes)
  scale            -- float x3 (12 bytes)
  rgba             -- uint8 x4 (4 bytes: RGB from SH DC, opacity from sigmoid)
  quaternion       -- uint8 x4 (4 bytes: quantized to [0, 255])
```

Splats are pre-sorted by a coverage metric (`scale_sum / opacity`) for
efficient rendering in viewers that don't perform per-frame sorting.

### Camera Export

Camera poses are exported as `cameras.json` for use in viewers
(`input_data.cpp:159-200`), containing per-camera: id, image name, dimensions,
focal lengths, position, and rotation matrix.

---

## Hyperparameter Reference

### Training Control

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| Iterations | `-n, --num-iters` | 30000 | Total training steps |
| Save interval | `-s, --save-every` | -1 (disabled) | Checkpoint frequency |
| Resume | `--resume` | "" | Path to PLY to resume from |

### Resolution Schedule

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| Downscale factor | `-d, --downscale-factor` | 1.0 | Fixed image scale factor |
| Num downscales | `--num-downscales` | 2 | Progressive resolution stages |
| Resolution schedule | `--resolution-schedule` | 3000 | Steps between resolution doublings |

### Gaussian Appearance

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| SH degree | `--sh-degree` | 3 | Maximum spherical harmonics degree (0-3) |
| SH degree interval | `--sh-degree-interval` | 1000 | Steps between SH degree increases |
| SSIM weight | `--ssim-weight` | 0.2 | Balance between L1 and SSIM loss |

### Adaptive Density Control

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| Refine every | `--refine-every` | 100 | Steps between densification cycles |
| Warmup length | `--warmup-length` | 500 | Steps before first densification |
| Reset alpha every | `--reset-alpha-every` | 30 | Refinement cycles between opacity resets |
| Densify grad threshold | `--densify-grad-thresh` | 0.0002 | Positional gradient norm trigger |
| Densify size threshold | `--densify-size-thresh` | 0.01 | Scale threshold for split vs. duplicate |
| Stop screen size at | `--stop-screen-size-at` | 4000 | Step to stop screen-size splitting |
| Split screen size | `--split-screen-size` | 0.05 | Screen fraction trigger for splitting |

### Hardcoded Constants

| Constant | Value | Location | Description |
|----------|-------|----------|-------------|
| Cull alpha threshold | 0.1 | `model.cpp:343` | Min opacity before pruning |
| Cull scale threshold | 0.5 | `model.cpp:435` | Max world-space scale |
| Cull screen size | 0.15 | `model.cpp:436` | Max screen-space fraction |
| Split samples | 2 | `model.cpp:357` | Children per split |
| Split scale factor | 1.6 | `model.cpp:372` | Scale reduction per split |
| Anti-aliasing blur | 0.3 | `forward.cu` | 2D covariance diagonal offset |
| Near plane | 0.001 | `model.cpp:113` | Projection near clip |
| Far plane | 1000.0 | `model.cpp:113` | Projection far clip |
| Tile size | 16x16 | `config.h` | Rasterization tile dimensions |
| Early termination | 1e-4 | `forward.cu` | Transmittance cutoff |
| Background color | (0.613, 0.010, 0.398) | `model.hpp:54` | nerfstudio default |

---

## Dependencies

| Library | Version | Purpose | License |
|---------|---------|---------|---------|
| **libtorch** (PyTorch C++) | 2.x | Tensor ops, autograd, GPU dispatch | BSD-3 |
| **OpenCV** | 4.x | Image I/O, undistortion, resizing | Apache 2.0 |
| **CUDA Toolkit** | 11.x+ | NVIDIA GPU kernels | NVIDIA EULA |
| **ROCm/HIP** | 5.7+ | AMD GPU kernels | MIT |
| **Metal** | (system) | Apple GPU shaders | Apple |
| **nlohmann_json** | 3.11.3 | JSON parsing for input formats | MIT |
| **nanoflann** | 1.5.5 | KD-tree for point spacing estimation | BSD |
| **cxxopts** | 3.2.0 | Command-line argument parsing | MIT |
| **glm** | 1.0.1 | Matrix math in CUDA/HIP kernels | MIT |
| **Pangolin** | (optional) | Real-time training visualization | MIT |

---

## References

1. Kerbl, B., Kopanas, G., Leimkuehler, T., & Drettakis, G. (2023). 3D Gaussian Splatting for Real-Time Radiance Field Rendering. *ACM Transactions on Graphics (SIGGRAPH)*, 42(4).

2. Zwicker, M., Pfister, H., van Baar, J., & Gross, M. (2001). EWA Volume Splatting. *Proceedings of IEEE Visualization*.

3. Zwicker, M., Pfister, H., van Baar, J., & Gross, M. (2002). EWA Splatting. *IEEE Transactions on Visualization and Computer Graphics*, 8(3).

4. Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE Transactions on Image Processing*, 13(4).

5. Ramamoorthi, R., & Hanrahan, P. (2001). An Efficient Representation for Irradiance Environment Maps. *Proceedings of ACM SIGGRAPH*.

6. Sloan, P., Kautz, J., & Snyder, J. (2002). Precomputed Radiance Transfer for Real-Time Rendering in Dynamic, Low-Frequency Lighting Environments. *Proceedings of ACM SIGGRAPH*.

7. Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *Proceedings of ICLR*.

8. Shoemake, K. (1992). Uniform Random Rotations. *Graphics Gems III*, Academic Press.

9. Barron, J. T., Mildenhall, B., Verbin, D., Hedman, P., & Srinivasan, P. P. (2022). Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields. *Proceedings of CVPR*.

10. Tancik, M., Weber, E., Ng, E., Li, R., Yi, B., et al. (2023). Nerfstudio: A Modular Framework for Neural Radiance Field Development. *ACM SIGGRAPH*.

11. Ye, V., et al. (2024). gsplat: An Open-Source Library for Gaussian Splatting. *arXiv preprint*.
