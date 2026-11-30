add_executable(arsenal_tests
    asset_cache_test.cpp
    descriptor_heap_allocator_test.cpp
    dynamic_resolution_test.cpp
    environment_cache_test.cpp
    fps_counter_test.cpp
    frame_pipeline_test.cpp
    gltf_cooker_test.cpp
    handles_test.cpp
    image_decode_test.cpp
    overlay_ui_test.cpp
    platform_cli_test.cpp
    radiance_cascades_test.cpp
    render_graph_test.cpp)
target_sources(arsenal_tests PRIVATE ../src/platform/cli.cpp)
target_include_directories(arsenal_tests PRIVATE ../src)
target_link_libraries(arsenal_tests
    PRIVATE arsenal::core arsenal::cooker arsenal::ui arsenal_image_decode Catch2::Catch2WithMain)
target_compile_definitions(arsenal_tests PRIVATE ARSENAL_TEST_FONT="${ARSENAL_OVERLAY_FONT}")
arsenal_set_project_warnings(arsenal_tests)

include(Catch)
catch_discover_tests(arsenal_tests)
