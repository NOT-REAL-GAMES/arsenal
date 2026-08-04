# Repository Guidelines

## Project Structure & Module Organization

This is a C++23 SDL3/Vulkan 1.4.357 renderer. Keep the root limited to CMake entry points, presets, documentation, and tooling. Place application code in `src/app/`, SDL integration in `src/platform/`, Vulkan code in `src/renderer/vulkan/`, rendering systems in `src/renderer/`, and public headers under `include/arsenal/`. Store shaders in `assets/shaders/`, tests in `tests/`, and CMake helpers in `cmake/`. FetchContent sources and all outputs belong under `build/` and must not be committed.

## Build, Test, and Development Commands

The initial scaffold must preserve this command interface:

- `cmake --preset dev` configures a Debug build with Ninja, validation layers, and shader compilation.
- `cmake --build --preset dev` builds the executable and shaders.
- `ctest --preset dev --output-on-failure` runs unit and integration tests.
- `cmake --preset release && cmake --build --preset release` creates an optimized build.

Add dependencies through CMake targets and pin reproducible versions.

## Rendering Architecture

Use dynamic rendering, Synchronization2, timeline semaphores, buffer device addresses, shader objects, mesh shaders, ray queries, and `VK_EXT_descriptor_heap`. These are hard requirements: query every feature, property, queue, and format, then emit a structured startup error on unsupported hardware. Do not add descriptor-set, descriptor-buffer, graphics-pipeline, vertex-pipeline, or non-RT fallbacks. Prefer GPU-driven work, batched submissions, mapped upload rings, transient aliasing, asynchronous transfers/compute, and render-graph-generated barriers. Preserve timestamps and debug labels; never trade correctness for speculative optimization.

## Coding Style & Naming Conventions

Use four spaces, UTF-8, LF endings, and the repository `.clang-format`/`.clang-tidy` configuration. Prefer RAII, value semantics, `std::span`, scoped enums, and explicit ownership; avoid raw owning pointers and manual Vulkan lifetime chains. Use `PascalCase` for types, `camelCase` for functions and variables, `kPascalCase` for constants, and `snake_case.cpp` filenames. Keep platform code out of renderer internals.

## Testing Guidelines

Write deterministic CPU tests for allocators, handles, graph scheduling, and synchronization planning. Name files `*_test.cpp`. GPU tests must enable `VK_LAYER_KHRONOS_validation`, fail on validation errors, state required features, and use small offscreen targets. Add regression images only with documented tolerances and stable reference hardware assumptions.

## Commit & Pull Request Guidelines

With no existing history, use Conventional Commits such as `feat(renderer): add descriptor heap allocator`. Keep commits focused. Pull requests must explain the change, performance/correctness impact, and tests run; link issues and include screenshots or GPU captures for visible changes. Report tested OS, GPU, driver, and Vulkan SDK versions.
