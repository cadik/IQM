add_library(IQM-HDRVDP3 STATIC
    corrdn.cpp
    spyr.cpp
    local_adapt.cpp
    sp0_model.cpp pathway_runtime.cpp pathway_quality.cpp pathway_masking.cpp pathway_comparison.cpp pathway_pool.cpp pathway_spyr.cpp mixed_filter.cpp
    sp0_double.cpp sp0_model_double.cpp
    mtf.cpp
    jnd.cpp
    jnd_double.cpp
    jnd_single.cpp
    spectral.cpp
    spectral_loader.cpp
    luminance.cpp
    evaluation.cpp
    csf.cpp
    resize.cpp
    quality.cpp
    quality_double.cpp
    map_gpu.cpp
    rgb_quality.cpp
    rgb_image.cpp
    srgb_quality96_runtime_double.cpp
    srgb_quality96_gpu_double.cpp
    srgb_quality96_double.cpp
    general_quality_double.cpp
    pq_single.cpp
    linear_color_single.cpp
    optical_response_single.cpp
    optical_single.cpp
    sp0_single.cpp
    sp0_single_gpu.cpp
    jnd_single_gpu.cpp
    adaptation_input_single_gpu_device.cpp
    local_adapt_single_gpu.cpp
    optical_mtf_gpu.cpp
    pq_display_single_gpu.cpp
    sp0_resident_gpu.cpp
    mutual_mask_resident_gpu.cpp
    residual_single_gpu.cpp
    gaussian_fft_gpu.cpp
    csf_single_gpu.cpp
    general_quality_single.cpp
    general_single_pathway.cpp
    projection_single_gpu.cpp
    comparison_single_gpu.cpp
    mutual_single_gpu.cpp
    padding_single_gpu.cpp
    adaptation_input_single_gpu.cpp
    comparison_resize_gpu.cpp
    srgb_display.cpp
    local_adaptation_resident_gpu.cpp
    optical_narrowing_gpu.cpp
    narrowing_resident_gpu.cpp
    optical_resident_gpu.cpp
    fft_inverse2d_gpu.cpp
    fft_inverse2d_inplace_gpu.cpp
    fft_inverse4320_inplace_gpu.cpp
    fft_inverse7680_gpu.cpp
    fft4320_gpu.cpp
    fft_gpu_single.cpp
    fft2d_gpu.cpp
)
add_library(IQM::HDRVDP3 ALIAS IQM-HDRVDP3)

find_package(Vulkan REQUIRED)

target_include_directories(IQM-HDRVDP3
        PRIVATE "../../include"

        PRIVATE "../../bin/shared"
        PRIVATE "../../bin/IQM"
        PRIVATE "../../lib/VkFFT/vkFFT"
)

if(MSVC)
    set_source_files_properties(pq_single.cpp linear_color_single.cpp optical_response_single.cpp optical_single.cpp sp0_single.cpp general_quality_single.cpp general_single_pathway.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
    set_source_files_properties(general_quality_double.cpp srgb_quality96_runtime_double.cpp srgb_quality96_gpu_double.cpp srgb_quality96_double.cpp rgb_quality.cpp rgb_image.cpp srgb_display.cpp jnd_double.cpp sp0_double.cpp sp0_model_double.cpp quality_double.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
    set_source_files_properties(evaluation.cpp luminance.cpp spectral.cpp spectral_loader.cpp sp0_model.cpp pathway_runtime.cpp pathway_quality.cpp pathway_masking.cpp pathway_comparison.cpp pathway_pool.cpp pathway_spyr.cpp mixed_filter.cpp jnd.cpp jnd_single.cpp csf.cpp resize.cpp quality.cpp map_gpu.cpp PROPERTIES COMPILE_OPTIONS "/fp:strict")
    target_compile_options(IQM-HDRVDP3 PRIVATE /W4)
else()
    set_source_files_properties(pq_single.cpp linear_color_single.cpp optical_response_single.cpp optical_single.cpp sp0_single.cpp general_quality_single.cpp general_single_pathway.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties(general_quality_double.cpp srgb_quality96_runtime_double.cpp srgb_quality96_gpu_double.cpp srgb_quality96_double.cpp rgb_quality.cpp rgb_image.cpp srgb_display.cpp jnd_double.cpp sp0_double.cpp sp0_model_double.cpp quality_double.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties(evaluation.cpp luminance.cpp spectral.cpp spectral_loader.cpp sp0_model.cpp pathway_runtime.cpp pathway_quality.cpp pathway_masking.cpp pathway_comparison.cpp pathway_pool.cpp pathway_spyr.cpp mixed_filter.cpp jnd.cpp jnd_single.cpp csf.cpp resize.cpp quality.cpp map_gpu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    target_compile_options(IQM-HDRVDP3 PRIVATE -Wall -Wextra)
endif()
target_link_libraries(IQM-HDRVDP3 PUBLIC Vulkan::Vulkan IQM::LibBase glslang SPIRV)

# HDR-VDP-3 dynamic resident FFT shader candidates
find_program(HDRVDP3_DYNAMIC_GLSLANG
    NAMES glslangValidator
    HINTS "$ENV{VULKAN_SDK}/Bin"
    REQUIRED
)

set(HDRVDP3_DYNAMIC_SHADER_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../shaders/hdrvdp3/resident_dynamic"
)

set(HDRVDP3_DYNAMIC_OUTPUT_DIR
    "${CMAKE_BINARY_DIR}/runtime/resident_dynamic"
)

file(GLOB HDRVDP3_DYNAMIC_SOURCES CONFIGURE_DEPENDS
    "${HDRVDP3_DYNAMIC_SHADER_DIR}/*.comp"
)

set(HDRVDP3_DYNAMIC_OUTPUTS)

foreach(shader IN LISTS HDRVDP3_DYNAMIC_SOURCES)
    get_filename_component(name "${shader}" NAME_WE)
    set(output "${HDRVDP3_DYNAMIC_OUTPUT_DIR}/${name}.spv")

    add_custom_command(
        OUTPUT "${output}"
        COMMAND ${CMAKE_COMMAND} -E make_directory
            "${HDRVDP3_DYNAMIC_OUTPUT_DIR}"
        COMMAND "${HDRVDP3_DYNAMIC_GLSLANG}"
            -V --target-env vulkan1.2
            -S comp "${shader}" -o "${output}"
        DEPENDS "${shader}"
        VERBATIM
    )

    list(APPEND HDRVDP3_DYNAMIC_OUTPUTS "${output}")
endforeach()

add_custom_target(hdrvdp3-resident-dynamic-shaders
    DEPENDS ${HDRVDP3_DYNAMIC_OUTPUTS}
)

add_dependencies(IQM-HDRVDP3
    hdrvdp3-resident-dynamic-shaders
)


# HDR-VDP-3 reproducible embedded shader headers.
find_package(Vulkan REQUIRED COMPONENTS glslc)

set(HDRVDP3_EMBEDDED_SOURCE_DIR
    "${PROJECT_SOURCE_DIR}/shaders/hdrvdp3")

set(HDRVDP3_EMBEDDED_OUTPUT_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/generated")

set(HDRVDP3_EMBEDDED_HEADERS)

function(hdrvdp3_generate_embedded_header source_name output_name)
    set(source
        "${HDRVDP3_EMBEDDED_SOURCE_DIR}/${source_name}.glsl")

    set(output
        "${HDRVDP3_EMBEDDED_OUTPUT_DIR}/hdrvdp3/${output_name}.inc")

    add_custom_command(
        OUTPUT "${output}"

        COMMAND ${CMAKE_COMMAND} -E make_directory
            "${HDRVDP3_EMBEDDED_OUTPUT_DIR}/hdrvdp3"

        COMMAND "${Vulkan_GLSLC_EXECUTABLE}"
            ${ARGN}
            "${source}"
            -o "${output}"
            -mfmt=c
            --target-env=vulkan1.2

        DEPENDS
            "${source}"
            "${HDRVDP3_EMBEDDED_SOURCE_DIR}/hdrvdp3_shared.glsl"

        COMMENT "Generating HDR-VDP-3 embedded header ${output_name}"

        VERBATIM
    )

    set(HDRVDP3_EMBEDDED_HEADERS
        ${HDRVDP3_EMBEDDED_HEADERS}
        "${output}"
        PARENT_SCOPE)
endfunction()

hdrvdp3_generate_embedded_header(
    hdrvdp3_corrdn
    hdrvdp3_corrdn)

hdrvdp3_generate_embedded_header(
    hdrvdp3_corrdn
    hdrvdp3_corrdn_native_tail
    -DIQM_CORRDN_NON_FMA)

hdrvdp3_generate_embedded_header(
    hdrvdp3_local_adapt_logclamp
    hdrvdp3_local_adapt_logclamp)

hdrvdp3_generate_embedded_header(
    hdrvdp3_local_adapt_pad
    hdrvdp3_local_adapt_pad)

hdrvdp3_generate_embedded_header(
    hdrvdp3_local_adapt_gaussian_h
    hdrvdp3_local_adapt_gaussian_h)

hdrvdp3_generate_embedded_header(
    hdrvdp3_local_adapt_gaussian_v
    hdrvdp3_local_adapt_gaussian_v)

hdrvdp3_generate_embedded_header(
    hdrvdp3_local_adapt_crop_exp
    hdrvdp3_local_adapt_crop_exp)

add_custom_target(hdrvdp3-embedded-shaders
    DEPENDS ${HDRVDP3_EMBEDDED_HEADERS})

add_dependencies(IQM-HDRVDP3
    hdrvdp3-embedded-shaders)

target_include_directories(IQM-HDRVDP3
    BEFORE PRIVATE "${HDRVDP3_EMBEDDED_OUTPUT_DIR}")
