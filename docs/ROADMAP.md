# Implementation Roadmap

Arsenal currently provides the reproducible foundation and a strict,
hardware-backed Vulkan visibility vertical slice. The repository builds the
application and cooker, validates every Slang module, and exercises the CPU
architecture and deterministic asset path with unit tests.

## Implemented

- C++23 CMake presets, pinned dependencies, Windows/Linux CI, formatting, and
  sanitizer configuration.
- SDL3 window and surface creation plus an exhaustive Vulkan capability probe.
  Unsupported devices receive structured JSON containing every unmet hard
  requirement.
- Vulkan 1.4 device and queue setup, per-queue timeline semaphores, VMA, two
  device-local descriptor heaps, two frames in flight, and resize-safe
  swapchain presentation using Synchronization2.
- Extension-generated resource/sampler descriptor blobs, mapped staging,
  device-local heap copies, heap-read barriers, push data, and a pipeline-free
  compute shader-object dispatch using direct descriptor-heap access.
- Cache-driven task/mesh/fragment shader-object rendering, reverse-Z depth,
  integer visibility IDs, fragment barycentrics, complete dynamic raster state,
  GPU timestamp queries, CPU submission timing, VMA budget reporting, and JSON
  benchmark percentiles.
- Generational handles, descriptor-heap arena allocation, timeline-deferred
  reuse, render-graph ordering/barrier synthesis/transient aliasing, dynamic
  resolution control, and versioned page-based `ARSN` caches with BLAKE3,
  64 KiB alignment, dependency validation, atomic replacement, and parallel reads.
- fastgltf import, generated normals and MikkTSpace tangents, quantized vertex
  streams, meshoptimizer cache/overdraw optimization, LODs, meshlets, bounds,
  scene hierarchy/TRS data, core and extended PBR material factors/texture
  bindings, source/dependency hashing, automatic cooking, offline BC4/BC5/BC7
  semantic texture variants, complete mip chains, RT-ready geometry, and
  critical-first device-local upload.
- Nonblocking scene load tickets, playable/streaming/ready publication stages,
  persistent timeline-retired staging, dedicated transfer-queue detail uploads,
  resident-mip-safe views, cancellation/priority controls, and streaming metrics.
- Compute-reconstructed glTF PBR, Proxima diffuse, prefiltered IBL, ray-query sun
  shadows, sorted transparency, adaptive exposure, AgX output, and SMAA.
- RenderDoc-friendly names and command labels, validation-error promotion,
  optional device-fault reports, capability/queue/heap export, frame pacing,
  and bounded CPU/GPU timestamp histories.
- A declarative ten-stage frame graph covering animation, acceleration
  structures, culling, visibility, lighting, ray effects, transparency,
  temporal post-processing, UI, and presentation.

## Next Milestones

1. Execute the graph with worker-recorded secondary command buffers; add HZB,
   frustum/LOD/cone/occlusion culling, and GPU-authored dispatch lists.
2. Add animation, skins, morph streams, and deformable BLAS updates.
3. Add clustered lighting, HZB-driven culling, delayed material visibility
   feedback, whole-texture eviction, and adaptive streaming budgets.
4. Add ray-query reflections/AO, temporal denoising, bloom, TAAU, and optional
   verified HDR output.
5. Add ImGui/Tracy diagnostics, golden-image GPU tests, hot reload rollback,
   JSON benchmark capture, and performance tuning against the fixed 1440p
   workload.

The vertical slice has run on an RTX 3080 Laptop GPU with `VK_EXT_descriptor_heap`
and the Vulkan 1.4.357 validation layer. Unsupported drivers remain intentionally
rejected; no compatibility renderer will be added.
