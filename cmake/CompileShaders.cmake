find_program(ARSENAL_SLANGC_EXECUTABLE
    NAMES slangc
    HINTS
        "${CMAKE_SOURCE_DIR}/.cache/tools/slang/bin"
        "$ENV{VULKAN_SDK}/Bin"
        "$ENV{VULKAN_SDK}/bin")
find_program(ARSENAL_SPIRV_VAL_EXECUTABLE
    NAMES spirv-val
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")

if(TARGET spirv-val)
    set(ARSENAL_SPIRV_VAL_COMMAND "$<TARGET_FILE:spirv-val>")
elseif(ARSENAL_SPIRV_VAL_EXECUTABLE)
    set(ARSENAL_SPIRV_VAL_COMMAND "${ARSENAL_SPIRV_VAL_EXECUTABLE}")
endif()

function(arsenal_add_slang_shader target source stage entry)
    if(NOT ARSENAL_SLANGC_EXECUTABLE OR NOT ARSENAL_SPIRV_VAL_COMMAND)
        message(FATAL_ERROR
            "slangc and the pinned spirv-val are required to build ${source}; run scripts/bootstrap first")
        return()
    endif()

    get_filename_component(shader_name "${source}" NAME_WE)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader_name}.${stage}.spv")
    set(reflection "${CMAKE_CURRENT_BINARY_DIR}/shaders/${shader_name}.${stage}.reflect.json")
    add_custom_command(
        OUTPUT "${output}" "${reflection}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND "${ARSENAL_SLANGC_EXECUTABLE}"
            -target spirv
            -profile spirv_1_6
            -capability spvDescriptorHeapEXT
            -spirv-unified-descriptor-heap-stride
            -emit-spirv-directly
            -stage "${stage}"
            -entry "${entry}"
            -O2
            -reflection-json "${reflection}"
            -o "${output}"
            "${source}"
        COMMAND "${ARSENAL_SPIRV_VAL_COMMAND}" --target-env vulkan1.4 "${output}"
        DEPENDS "${source}" ${ARGN}
        VERBATIM)
    add_custom_target(${target} ALL DEPENDS "${output}" "${reflection}")
endfunction()
