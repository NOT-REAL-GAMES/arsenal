# Arsenal

Arsenal is a C++23 SDL3/Vulkan 1.4 renderer sandbox built around descriptor heaps, shader
objects, mesh shaders, GPU-driven visibility rendering, and ray-query effects. It intentionally
has no legacy descriptor or graphics-pipeline backend.

## Prerequisites

- CMake 3.30+, Ninja, Git, and a C++23 compiler (Clang/clang-cl is primary).
- A Vulkan loader and driver exposing Vulkan 1.4 plus the required extensions reported by
  `arsenal` at startup.
- The pinned Slang 2026.14.1 binary installed by the bootstrap script.

Run `scripts/bootstrap.ps1` on Windows or `scripts/bootstrap.sh` on Linux to download and
checksum the pinned Slang binary into `.cache/tools`. CMake builds `spirv-val` from the exact
SPIR-V Tools and SPIR-V Headers revisions used by that Slang release.

The current development commands are:

```text
cmake --preset dev
cmake --build --preset dev
ctest --preset dev --output-on-failure
```

Run `arsenal --help` for sandbox options and `arsenal_cook --help` for the cache cooker.
Unsupported GPUs receive a structured capability report rather than a fallback renderer.

Cook packaged assets with the bounded parallel texture cooker:

```text
build/dev/arsenal_cook model.gltf --output model.arse
build/dev/arsenal_cook model.gltf --output model.arse --force --workers 8
```

The worker count defaults to `clamp(hardware_concurrency - 2, 2, 8)`. Source images are decoded
once, semantic variants share their decoded pixels, and mip generation plus direct BC4/BC5/BC7
encoding runs concurrently. The completion line reports geometry, texture, write, and total time.

Load a scene with an optional Radiance environment:

```text
build/dev/arsenal --scene model.glb --environment studio.hdr --validation
```

Scene cooking, texture preparation, GPU upload, and acceleration-structure construction run through
an asynchronous load ticket. SDL events and frame submission remain responsive throughout loading;
the window title and log report the active stage. A scene is published once geometry, acceleration
structures, descriptors, and the texture mip tails are resident, then optional texture detail streams
coarse-to-fine in the background. Large BLAS sets are validated and built in bounded batches;
closing the application requests cancellation between upload and acceleration-structure batches.

Version 9 `.arse` packages use 64 KiB-aligned, independently hashed pages. BLAKE3 validation,
platform range reads, and meshoptimizer decoding run on a bounded worker pool. GPU-ready BC4/BC5/BC7
mips and RT geometry are uploaded through a persistent mapped staging ring in timeline-retired batches;
foreground loads use a 64 MiB budget and automatically fall back to 8 MiB per batch during gameplay.
Standalone caches from older versions fail with a version diagnostic; source glTF/GLB inputs recook.

`--raster compute|hybrid` builds the visibility buffer with a compute rasterizer ported from
Sunshaft (64-bit atomic depth | payload, merged into the visibility attachments). Hybrid picks per
cluster each frame, as Nanite does: clusters whose triangles average under
`--raster-triangle-pixels` of screen area (default 4) go to compute, the rest stay on mesh shaders,
so a dense model and a low-poly level in one scene each get the rasterizer that suits them. The
default `mesh` path is unchanged.
Every frame the renderer builds its draw list on the GPU from the scene's instances, including
`EXT_mesh_gpu_instancing` ones: instances outside the view or under `--cull-pixels` (default 2)
are skipped, each remaining instance draws its coarsest LOD whose error projects under
`--lod-error-pixels` (default 2), and that LOD's clusters are frustum-culled. Foliage made of
disconnected cards gets its LODs from meshoptimizer's sloppy simplifier.
`scripts/make_dense_spheres.py` generates the 33-million-triangle test scene used to compare them.

Use F1 for the post-shading wireframe overlay and F2 to hide the environment background while
leaving IBL enabled. Environment intensity/rotation and exposure bias are also available from the
CLI. Processed FP16 IBL data is cached beside the source under `.arsenal-cache/`.
`--hdr auto` remains on SDR until OS-level HDR state can be verified; use `--hdr on` to explicitly
request a supported HDR10 or scRGB surface.

The camera begins in orbit mode. Press WASD to enter freelook, use Space/Ctrl to move vertically,
and hold Shift for a 4x speed boost. Right-click toggles captured relative-mouse look, Escape
releases the mouse, and Home resets the camera to the scene-framing orbit.

On Windows, Arsenal ignores a `VK_LAYER_PATH` when none of its directories exist and disables a
stale Vulkan Configurator override for its own process. To remove an obsolete user override for all
Vulkan applications, run
`[Environment]::SetEnvironmentVariable('VK_LAYER_PATH', $null, 'User')` in PowerShell, then restart
the terminal or desktop application. `--no-validation` remains available for release-style runs.

## Current implementation stage

The working renderer uses reverse-Z visibility rasterization followed by compute reconstruction,
glTF metallic-roughness PBR with Proxima diffuse and Schlick-GGX direct lighting, prefiltered IBL,
a directional sun, alpha-aware ray-query shadows,
highlight-protected histogram exposure, AgX SDR/HDR10 presentation, display-linear SMAA with a
residual subpixel resolve, linear scRGB output, derivative-based specular antialiasing, and a GPU
radix-sorted forward transparency/transmission pass. Static primitive BLASes are compacted at load
and instanced through a descriptor-heap TLAS.
The cooker embeds GLB textures, preserves UV0/UV1 and static world transforms, generates semantic
mip chains and meshoptimizer meshlets/LODs, and writes deterministic versioned caches. Direct BC
encoding avoids the former UASTC intermediate/transcode step. Benchmark
JSON includes adapted exposure, shadow/AS memory, per-pass GPU timings, and memory-budget usage.
