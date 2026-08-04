# Third-Party Dependencies

All required dependencies are pinned to immutable Git revisions in `cmake/Dependencies.cmake`.
Required libraries use permissive licenses: Vulkan-Headers/Volk/meshoptimizer/Dear ImGui (MIT),
SDL3/MikkTSpace (zlib), Vulkan Memory Allocator (MIT), spdlog (MIT), fastgltf (MIT), KTX-Software
and Slang (Apache-2.0; Slang includes the LLVM exception), SPIR-V Tools (Apache-2.0), Tracy
(BSD-3-Clause), stb and bc7enc_rdo (MIT/public domain), and Catch2 (BSL-1.0). Deferred rendering dependencies are declared at immutable
revisions but materialized only by their consuming module. Dependency updates must include a
license review and successful Windows/Linux CI run.

The Proxima diffuse and Schlick-GGX equations in `assets/shaders/proxima_ggx.slang` are adapted
from ElSuicio's MIT-licensed Godot implementation of The Callisto Protocol lighting model. The
source and license notice are available at
<https://godotshaders.com/shader/proxima-ggx-the-callisto-protocol-light-model/>.
