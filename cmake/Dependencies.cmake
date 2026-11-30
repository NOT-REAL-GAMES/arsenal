include(FetchContent)

set(FETCHCONTENT_QUIET OFF)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build third-party dependencies statically" FORCE)

set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_TESTS OFF CACHE BOOL "" FORCE)
set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(SDL
    GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
    GIT_TAG 8e37db5e797b6167f3a00d697d816a684bd259c7)

FetchContent_Declare(VulkanHeaders
    GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
    GIT_TAG 354fab82dbd91d2526a41ee4dbfff1012a623798)

set(VOLK_PULL_IN_VULKAN OFF CACHE BOOL "" FORCE)
FetchContent_Declare(volk
    GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG 776893306c5d3b22b6185b5d4a258b81d94572bf)

FetchContent_Declare(VulkanMemoryAllocator
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG 3aa921224c154a0d2c43912bc88e1c42ce1f7607)

# These are the exact submodule revisions used by Slang v2026.14.1. Building
# the validator here avoids accepting descriptor-heap SPIR-V with an older
# system spirv-val that does not know SPV_EXT_descriptor_heap.
set(SPIRV_SKIP_TESTS ON CACHE BOOL "" FORCE)
set(SPIRV_SKIP_EXECUTABLES OFF CACHE BOOL "" FORCE)
set(SPIRV_WERROR OFF CACHE BOOL "" FORCE)
FetchContent_Declare(spirv_headers
    GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Headers.git
    GIT_TAG 29981f65241605e08b0ede4cfeb999fe3b723c6a
    EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(spirv_headers)
set(SPIRV-Headers_SOURCE_DIR "${spirv_headers_SOURCE_DIR}" CACHE PATH "" FORCE)
FetchContent_Declare(spirv_tools
    GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Tools.git
    GIT_TAG 0d6fd73ca73830ccab5fa1f00ed5ed40124e2c55
    EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(spirv_tools)

set(SPDLOG_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_SHARED OFF CACHE BOOL "" FORCE)
FetchContent_Declare(spdlog
    GIT_REPOSITORY https://github.com/gabime/spdlog.git
    GIT_TAG 79524ddd08a4ec981b7fea76afd08ee05f83755d)

set(FASTGLTF_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(FASTGLTF_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(FASTGLTF_ENABLE_DOCS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(fastgltf
    GIT_REPOSITORY https://github.com/spnda/fastgltf.git
    GIT_TAG 0d1b67a28c4950ea2deb796702006dcbe31e02b3)

set(MESHOPT_BUILD_DEMO OFF CACHE BOOL "" FORCE)
set(MESHOPT_BUILD_GLTFPACK OFF CACHE BOOL "" FORCE)
FetchContent_Declare(meshoptimizer
    GIT_REPOSITORY https://github.com/zeux/meshoptimizer.git
    GIT_TAG dc9d09ed83e1004aef47a1c3c597e0ec64848a37)

# Pinned now so later rendering milestones do not silently select moving
# branches. These are materialized only by the modules that consume them.
FetchContent_Declare(Slang
    GIT_REPOSITORY https://github.com/shader-slang/slang
    GIT_TAG 247ed12a05ac61ed1ca8e8406abb452a73f3fd4b)
FetchContent_Declare(MikkTSpace
    GIT_REPOSITORY https://github.com/mmikk/MikkTSpace.git
    GIT_TAG 3e895b49d05ea07e4c2133156cfa94369e19e409)
FetchContent_Declare(KTX
    GIT_REPOSITORY https://github.com/KhronosGroup/KTX-Software.git
    GIT_TAG 4d6fc70eaf62ad0558e63e8d97eb9766118327a6)
FetchContent_Declare(imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG b48d1afbe8ee8b238e2961dc363a949dd7304e23)
FetchContent_Declare(Tracy
    GIT_REPOSITORY https://github.com/wolfpld/tracy.git
    GIT_TAG 05cceee0df3b8d7c6fa87e9638af311dbabc63cb)
FetchContent_Declare(stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG 2c980bb59875b0d32144a71867fbdebb2f77cd20)
FetchContent_Declare(blake3
    GIT_REPOSITORY https://github.com/BLAKE3-team/BLAKE3.git
    GIT_TAG 93a431c78a52d7ccf0f366f106467f5070e6075e)
FetchContent_Declare(bc7enc_rdo
    GIT_REPOSITORY https://github.com/richgel999/bc7enc_rdo.git
    GIT_TAG b9438627eef73a1157e84201b6fa6eb2ffd6d9f0
    # Populate the pinned sources without inheriting the upstream benchmark
    # executable and its global compiler flags.
    SOURCE_SUBDIR arsenal-no-cmake)

set(KTX_FEATURE_DOC OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_TESTS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_TOOLS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_LOADTEST_APPS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_VULKAN OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_GL_UPLOAD OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_STATIC_LIBRARY ON CACHE BOOL "" FORCE)
set(KTX_FEATURE_SHARED_LIBRARY OFF CACHE BOOL "" FORCE)

# DejaVu Sans for the settings overlay, rasterized at start-up with stb_truetype. Bitstream
# Vera / DejaVu license; see LICENSE in the archive.
FetchContent_Declare(dejavu_fonts
    URL https://github.com/dejavu-fonts/dejavu-fonts/releases/download/version_2_37/dejavu-fonts-ttf-2.37.tar.bz2
    URL_HASH SHA256=fa9ca4d13871dd122f61258a80d01751d603b4d3ee14095d65453b4e846e17d7
    SOURCE_SUBDIR arsenal-no-cmake)

FetchContent_MakeAvailable(
    dejavu_fonts
    VulkanHeaders
    volk
    VulkanMemoryAllocator
    SDL
    spdlog
    fastgltf
    meshoptimizer
    MikkTSpace
    stb
    blake3
    bc7enc_rdo)

add_library(arsenal_blake3 STATIC
    "${blake3_SOURCE_DIR}/c/blake3.c"
    "${blake3_SOURCE_DIR}/c/blake3_dispatch.c"
    "${blake3_SOURCE_DIR}/c/blake3_portable.c")
target_include_directories(arsenal_blake3 PUBLIC "${blake3_SOURCE_DIR}/c")
target_compile_definitions(arsenal_blake3 PRIVATE
    BLAKE3_NO_SSE2 BLAKE3_NO_SSE41 BLAKE3_NO_AVX2 BLAKE3_NO_AVX512)
if(MSVC)
    target_compile_options(arsenal_blake3 PRIVATE $<$<CONFIG:Debug>:/O2>)
else()
    target_compile_options(arsenal_blake3 PRIVATE $<$<CONFIG:Debug>:-O3>)
endif()

add_library(arsenal_bcenc STATIC
    "${bc7enc_rdo_SOURCE_DIR}/bc7enc.cpp"
    "${bc7enc_rdo_SOURCE_DIR}/rgbcx.cpp")
target_include_directories(arsenal_bcenc SYSTEM PUBLIC "${bc7enc_rdo_SOURCE_DIR}")
if(MSVC)
    target_compile_options(arsenal_bcenc PRIVATE /W0 $<$<CONFIG:Debug>:/O2>)
else()
    target_compile_options(arsenal_bcenc PRIVATE -w $<$<CONFIG:Debug>:-O3>)
endif()

if(NOT TARGET mikktspace)
    add_library(mikktspace STATIC
        "${mikktspace_SOURCE_DIR}/mikktspace.c")
    target_include_directories(mikktspace PUBLIC "${mikktspace_SOURCE_DIR}")
endif()

# The settings overlay's font atlas and immediate-mode widgets (CPU only).
add_library(arsenal_stb_truetype STATIC "${CMAKE_CURRENT_LIST_DIR}/../src/app/stb_truetype.cpp")
target_include_directories(arsenal_stb_truetype SYSTEM PUBLIC "${stb_SOURCE_DIR}")
if(MSVC)
    target_compile_options(arsenal_stb_truetype PRIVATE /W0)
else()
    target_compile_options(arsenal_stb_truetype PRIVATE -w)
endif()
set(ARSENAL_OVERLAY_FONT "${dejavu_fonts_SOURCE_DIR}/ttf/DejaVuSans.ttf")

add_library(arsenal_image_decode STATIC
    "${CMAKE_CURRENT_LIST_DIR}/../src/assets/image_decode.cpp")
target_include_directories(arsenal_image_decode
    PUBLIC "${CMAKE_CURRENT_LIST_DIR}/../include"
    SYSTEM PRIVATE "${stb_SOURCE_DIR}")
if(MSVC)
    target_compile_options(arsenal_image_decode PRIVATE /W0 $<$<CONFIG:Debug>:/O2>)
else()
    target_compile_options(arsenal_image_decode PRIVATE -w $<$<CONFIG:Debug>:-O2>)
endif()

if(ARSENAL_BUILD_TESTS)
    set(CATCH_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
    set(CATCH_INSTALL_EXTRAS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG dfc2dff8d70d083c60c1c6986030e5389a867a93)
    FetchContent_MakeAvailable(Catch2)
endif()
