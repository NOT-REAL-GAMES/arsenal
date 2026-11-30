cmake_minimum_required(VERSION 3.30)
project(Arsenal VERSION 0.1.0 LANGUAGES C CXX)

option(ARSENAL_BUILD_TESTS "Build CPU unit tests" ON)
option(ARSENAL_BUILD_TOOLS "Build asset tools" ON)
option(ARSENAL_ENABLE_VALIDATION "Request Vulkan validation layers" ON)
option(ARSENAL_ENABLE_SANITIZERS "Enable ASan and UBSan" OFF)
option(ARSENAL_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(SDL_X11_XTEST OFF CACHE BOOL "" FORCE)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerWarnings)
include(Dependencies)
include(CompileShaders)

add_library(arsenal_core STATIC
    src/renderer/descriptor_heap_allocator.cpp
    src/renderer/dynamic_resolution.cpp
    src/renderer/frame_pipeline.cpp
    src/renderer/radiance_cascades.cpp
    src/renderer/render_graph.cpp
    src/assets/cache.cpp
    src/assets/environment_cache.cpp
    src/assets/page_reader.cpp
    src/platform/file_range_reader.cpp)
add_library(arsenal::core ALIAS arsenal_core)
target_include_directories(arsenal_core PUBLIC include PRIVATE src)
target_compile_features(arsenal_core PUBLIC cxx_std_23)
target_link_libraries(arsenal_core PRIVATE arsenal_blake3 meshoptimizer)
arsenal_set_project_warnings(arsenal_core)
if(MSVC)
    set_property(SOURCE src/assets/cache.cpp APPEND PROPERTY
        COMPILE_OPTIONS $<$<CONFIG:Debug>:/O2>)
else()
    set_property(SOURCE src/assets/cache.cpp APPEND PROPERTY
        COMPILE_OPTIONS $<$<CONFIG:Debug>:-O2>)
endif()

add_library(arsenal_cooker STATIC src/assets/gltf_cooker.cpp src/assets/impostor_baker.cpp
            src/assets/texture_cooker.cpp)
add_library(arsenal::cooker ALIAS arsenal_cooker)
target_include_directories(arsenal_cooker PUBLIC include PRIVATE src)
target_link_libraries(arsenal_cooker
    PUBLIC arsenal::core
    PRIVATE fastgltf::fastgltf meshoptimizer mikktspace arsenal_image_decode arsenal_bcenc)
arsenal_set_project_warnings(arsenal_cooker)
if(NOT MSVC)
    # fastgltf's public templates trigger these diagnostics at instantiation sites.
    target_compile_options(arsenal_cooker PRIVATE -Wno-float-conversion -Wno-shadow
        $<$<CONFIG:Debug>:-O2>)
else()
    # Cooking is an offline data transform; keep it optimized even when the
    # renderer is built with the dev preset.
    target_compile_options(arsenal_cooker PRIVATE $<$<CONFIG:Debug>:/O2>)
endif()

add_library(arsenal_runtime STATIC
    src/renderer/renderer.cpp
    src/renderer/vulkan/vulkan_context.cpp
    src/renderer/vulkan/vma.cpp)
add_library(arsenal::runtime ALIAS arsenal_runtime)
target_include_directories(arsenal_runtime PUBLIC include PRIVATE src)
target_link_libraries(arsenal_runtime
    PUBLIC arsenal::core
    PRIVATE arsenal::cooker arsenal_image_decode SDL3::SDL3-static volk::volk
            GPUOpen::VulkanMemoryAllocator spdlog::spdlog)
target_compile_definitions(arsenal_runtime
    PRIVATE SDL_MAIN_HANDLED VK_NO_PROTOTYPES
    PUBLIC $<$<BOOL:${ARSENAL_ENABLE_VALIDATION}>:ARSENAL_DEFAULT_VALIDATION=1>)
arsenal_set_project_warnings(arsenal_runtime)
if(NOT MSVC)
    target_compile_options(arsenal_runtime PRIVATE -Wno-missing-field-initializers)
endif()

add_library(arsenal_ui STATIC src/app/font_atlas.cpp src/app/overlay_ui.cpp)
add_library(arsenal::ui ALIAS arsenal_ui)
target_include_directories(arsenal_ui PUBLIC include src)
target_link_libraries(arsenal_ui PRIVATE arsenal_stb_truetype)
arsenal_set_project_warnings(arsenal_ui)

add_executable(arsenal src/app/main.cpp src/platform/cli.cpp)
target_include_directories(arsenal PRIVATE src)
target_link_libraries(arsenal PRIVATE arsenal::runtime arsenal::ui SDL3::SDL3-static spdlog::spdlog)
arsenal_set_project_warnings(arsenal)
# The overlay font ships next to the executable, like the compiled shaders.
add_custom_command(TARGET arsenal POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:arsenal>/fonts"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ARSENAL_OVERLAY_FONT}" "$<TARGET_FILE_DIR:arsenal>/fonts/"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${dejavu_fonts_SOURCE_DIR}/LICENSE"
            "$<TARGET_FILE_DIR:arsenal>/fonts/DejaVu-LICENSE")

if(ARSENAL_BUILD_TOOLS)
    add_executable(arsenal_cook src/tools/cook_main.cpp)
    target_link_libraries(arsenal_cook PRIVATE arsenal::cooker)
    arsenal_set_project_warnings(arsenal_cook)
endif()

arsenal_add_slang_shader(arsenal_shader_smoke
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/smoke.slang" compute main)
arsenal_add_slang_shader(arsenal_shader_visibility_mesh
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/visibility.slang" mesh meshMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/compute_raster_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_compute_raster
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/compute_raster.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/compute_raster_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_instance_cull
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/instance_cull.slang" compute cullMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/impostor_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_instance_occlusion
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/instance_occlusion.slang" compute occlusionMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/instance_cull.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/impostor_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_hzb_build
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/hzb_build.slang" compute hzbMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/instance_cull.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/impostor_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_draw_expand
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_expand.slang" compute expandMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/instance_cull.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/impostor_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_draw_finalize
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_finalize.slang" compute finalizeMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/instance_cull.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/impostor_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_impostor_mesh
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/impostor.slang" mesh meshMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/impostor_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_impostor_fragment
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/impostor.slang" fragment fragmentMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/impostor_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_raster_classify
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/raster_classify.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/compute_raster_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_raster_resolve
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/raster_resolve.slang" fragment fragmentMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/compute_raster_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_raster_resolve_mesh
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/raster_resolve.slang" mesh meshMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/compute_raster_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_visibility_task
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/visibility.slang" amplification taskMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/compute_raster_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_visibility_fragment
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/visibility.slang" fragment fragmentMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/compute_raster_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/draw_list_common.slang")
arsenal_add_slang_shader(arsenal_shader_pbr_compute
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/pbr.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/impostor_common.slang")
arsenal_add_slang_shader(arsenal_shader_reflection_trace
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_trace.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/hit_shading.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang")
arsenal_add_slang_shader(arsenal_shader_reflection_temporal
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_temporal.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang")
arsenal_add_slang_shader(arsenal_shader_reflection_filter
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_filter.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang")
arsenal_add_slang_shader(arsenal_shader_reflection_composite
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_composite.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang")
arsenal_add_slang_shader(arsenal_shader_sun_shadow
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/sun_shadow.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang")
arsenal_add_slang_shader(arsenal_shader_sun_shadow_resolve
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/sun_shadow_resolve.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang")
arsenal_add_slang_shader(arsenal_shader_overlay_mesh
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/overlay.slang" mesh meshMain)
arsenal_add_slang_shader(arsenal_shader_overlay_fragment
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/overlay.slang" fragment fragmentMain)
arsenal_add_slang_shader(arsenal_shader_gi_insert_pixels
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_insert_pixels.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/hit_shading.slang")
arsenal_add_slang_shader(arsenal_shader_gi_assign
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_assign.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/hit_shading.slang")
arsenal_add_slang_shader(arsenal_shader_gi_count_pixels
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_count_pixels.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/hit_shading.slang")
arsenal_add_slang_shader(arsenal_shader_gi_insert_parents
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_insert_parents.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/hit_shading.slang")
arsenal_add_slang_shader(arsenal_shader_gi_link
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_link.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/hit_shading.slang")
arsenal_add_slang_shader(arsenal_shader_gi_offsets
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_offsets.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/hit_shading.slang")
arsenal_add_slang_shader(arsenal_shader_gi_trace
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_trace.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/hit_shading.slang")
arsenal_add_slang_shader(arsenal_shader_gi_merge
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_merge.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/hit_shading.slang")
arsenal_add_slang_shader(arsenal_shader_gi_composite
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_composite.slang" compute main
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/hit_shading.slang")
arsenal_add_slang_shader(arsenal_shader_transparent_sort
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/transparent_sort.slang" compute main)
arsenal_add_slang_shader(arsenal_shader_forward_task
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/forward.slang" amplification taskMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang")
arsenal_add_slang_shader(arsenal_shader_forward_mesh
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/forward.slang" mesh meshMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang")
arsenal_add_slang_shader(arsenal_shader_forward_fragment
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/forward.slang" fragment fragmentMain
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/proxima_ggx.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/ray_tracing.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/scene_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/gi_common.slang"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/reflection_common.slang")
arsenal_add_slang_shader(arsenal_shader_exposure_histogram
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/exposure_histogram.slang" compute main)
arsenal_add_slang_shader(arsenal_shader_exposure_reduce
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/exposure_reduce.slang" compute main)
arsenal_add_slang_shader(arsenal_shader_tone_map
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/tone_map.slang" compute main)
arsenal_add_slang_shader(arsenal_shader_smaa_edges
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/smaa_edges.slang" compute main)
arsenal_add_slang_shader(arsenal_shader_smaa_weights
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/smaa_weights.slang" compute main)
arsenal_add_slang_shader(arsenal_shader_smaa_neighborhood
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/smaa_neighborhood.slang" compute main)
arsenal_add_slang_shader(arsenal_shader_present_mesh
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/present.slang" mesh meshMain)
arsenal_add_slang_shader(arsenal_shader_present_fragment
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/shaders/present.slang" fragment fragmentMain)

if(TARGET arsenal_shader_smoke
   AND TARGET arsenal_shader_visibility_mesh
   AND TARGET arsenal_shader_visibility_task
   AND TARGET arsenal_shader_visibility_fragment
   AND TARGET arsenal_shader_pbr_compute
   AND TARGET arsenal_shader_transparent_sort
   AND TARGET arsenal_shader_forward_task
   AND TARGET arsenal_shader_forward_mesh
   AND TARGET arsenal_shader_forward_fragment
   AND TARGET arsenal_shader_exposure_histogram
   AND TARGET arsenal_shader_exposure_reduce
   AND TARGET arsenal_shader_tone_map
   AND TARGET arsenal_shader_smaa_edges
   AND TARGET arsenal_shader_smaa_weights
   AND TARGET arsenal_shader_smaa_neighborhood
   AND TARGET arsenal_shader_present_mesh
   AND TARGET arsenal_shader_present_fragment
   AND TARGET arsenal_shader_reflection_trace
   AND TARGET arsenal_shader_reflection_temporal
   AND TARGET arsenal_shader_reflection_filter
   AND TARGET arsenal_shader_reflection_composite
   AND TARGET arsenal_shader_gi_insert_pixels
   AND TARGET arsenal_shader_gi_assign
   AND TARGET arsenal_shader_gi_count_pixels
   AND TARGET arsenal_shader_gi_insert_parents
   AND TARGET arsenal_shader_gi_link
   AND TARGET arsenal_shader_gi_offsets
   AND TARGET arsenal_shader_gi_trace
   AND TARGET arsenal_shader_gi_merge
   AND TARGET arsenal_shader_gi_composite
   AND TARGET arsenal_shader_sun_shadow
   AND TARGET arsenal_shader_sun_shadow_resolve
   AND TARGET arsenal_shader_overlay_mesh
   AND TARGET arsenal_shader_overlay_fragment)
    add_dependencies(arsenal
        arsenal_shader_smoke
        arsenal_shader_visibility_mesh
        arsenal_shader_visibility_task
        arsenal_shader_visibility_fragment
        arsenal_shader_compute_raster
        arsenal_shader_raster_classify
        arsenal_shader_instance_cull
        arsenal_shader_instance_occlusion
        arsenal_shader_hzb_build
        arsenal_shader_impostor_mesh
        arsenal_shader_impostor_fragment
        arsenal_shader_draw_expand
        arsenal_shader_draw_finalize
        arsenal_shader_raster_resolve
        arsenal_shader_raster_resolve_mesh)
    add_dependencies(arsenal
        arsenal_shader_pbr_compute
        arsenal_shader_transparent_sort
        arsenal_shader_forward_task
        arsenal_shader_forward_mesh
        arsenal_shader_forward_fragment
        arsenal_shader_exposure_histogram
        arsenal_shader_exposure_reduce
        arsenal_shader_tone_map
        arsenal_shader_smaa_edges
        arsenal_shader_smaa_weights
        arsenal_shader_smaa_neighborhood
        arsenal_shader_present_mesh
        arsenal_shader_present_fragment
        arsenal_shader_reflection_trace
        arsenal_shader_reflection_temporal
        arsenal_shader_reflection_filter
        arsenal_shader_reflection_composite)
    add_dependencies(arsenal
        arsenal_shader_gi_insert_pixels
        arsenal_shader_gi_assign
        arsenal_shader_gi_count_pixels
        arsenal_shader_gi_insert_parents
        arsenal_shader_gi_link
        arsenal_shader_gi_offsets
        arsenal_shader_gi_trace
        arsenal_shader_gi_merge
        arsenal_shader_gi_composite)
    add_dependencies(arsenal
        arsenal_shader_sun_shadow
        arsenal_shader_sun_shadow_resolve
        arsenal_shader_overlay_mesh
        arsenal_shader_overlay_fragment)
endif()

if(ARSENAL_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
