cmake_minimum_required(VERSION 3.29)
project(IQM LANGUAGES CXX)

option(IQM_HDRVDP3_DELIVERY_ONLY "Build main IQM with the scope-frozen live-hybrid profile only" OFF)
if(IQM_HDRVDP3_DELIVERY_ONLY)
    include(cmake/HDRVDP3Delivery.cmake)
    return()
endif()

# option only ever useful for debugging/visualization of intermediate results
option(ENABLE_RENDERDOC "Enable RenderDoc capture support" OFF)

# options for methods
option(SSIM "Compile SSIM Metric" ON)
option(SVD "Compile SVD Metric" ON)
option(FSIM "Compile FSIM Metric" ON)
option(FLIP "Compile FLIP Metric" ON)
option(PSNR "Compile PSNR Metric" ON)
option(LPIPS "Compile LPIPS Metric" ON)
option(HDRVDP3 "Compile HDR-VDP-3 Metric" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DVULKAN_HPP_NO_CONSTRUCTORS")
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(LIBRARY_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/lib)
set(PROFILE_NAME ${PROJECT_NAME}-profile)

add_subdirectory(lib/VkFFT)
add_subdirectory(src)
add_subdirectory(bin)
if(WIN32)
    target_link_directories(IQM PRIVATE
        "$ENV{VULKAN_SDK}/Lib"
    )
endif()


# HDRVDP3_RESIDENT_MATH_RUNTIME
if(HDRVDP3)
    find_package(Vulkan REQUIRED COMPONENTS glslangValidator)

    set(HDRVDP3_RUNTIME_DIR "${CMAKE_BINARY_DIR}/runtime")
    set(HDRVDP3_RESIDENT_SHADER_DIR
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/hdrvdp3")

    function(hdrvdp3_compile_resident_shader source_name output_name)
        set(source "${HDRVDP3_RESIDENT_SHADER_DIR}/${source_name}")
        set(output "${HDRVDP3_RUNTIME_DIR}/${output_name}")

        add_custom_command(
            OUTPUT "${output}"
            COMMAND ${CMAKE_COMMAND} -E make_directory
                "${HDRVDP3_RUNTIME_DIR}"
            COMMAND "${Vulkan_GLSLANG_VALIDATOR_EXECUTABLE}"
                -V --target-env vulkan1.2 -S comp
                "${source}" -o "${output}"
            DEPENDS "${source}"
            COMMENT "Compiling HDR-VDP-3 runtime shader ${output_name}"
            VERBATIM
        )

        set(HDRVDP3_RESIDENT_OUTPUTS
            ${HDRVDP3_RESIDENT_OUTPUTS} "${output}"
            PARENT_SCOPE)
    endfunction()

    hdrvdp3_compile_resident_shader(
        hdrvdp3_pq_display_single_fp64.comp
        pq_display_fp64.spv)

    hdrvdp3_compile_resident_shader(
        hdrvdp3_jnd_resident.comp
        jnd_resident.spv)

    hdrvdp3_compile_resident_shader(
        hdrvdp3_civdm_log.comp
        civdm_log.spv)

    hdrvdp3_compile_resident_shader(
        hdrvdp3_civdm_probability.comp
        civdm_probability.spv)

    hdrvdp3_compile_resident_shader(hdrvdp3_csf_log.comp csf_log.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_masked_difference_single.comp masked_difference_single.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_visibility_band.comp visibility_band.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_reconstruction.comp reconstruction.spv)
hdrvdp3_compile_resident_shader(hdrvdp3_probability.comp probability.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_pupil_resident.comp pupil_resident.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_pooling_terms.comp pooling_terms.spv)
hdrvdp3_compile_resident_shader(hdrvdp3_pooling_reduce.comp pooling_reduce.spv)
hdrvdp3_compile_resident_shader(hdrvdp3_final_score_single.comp final_score_single.spv)

    hdrvdp3_compile_resident_shader(
        hdrvdp3_gaussian_fft.comp
        gaussian_fft.spv)

    hdrvdp3_compile_resident_shader(hdrvdp3_civdm_dilate.comp civdm_dilate.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_comparison_resident.comp comparison_resident.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_comparison_resize.comp comparison_resize_resident.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_csf_generate.comp csf_generate.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_csf_resize.comp csf_resize.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_csf_sample.comp csf_sample.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_laplacian.comp laplacian.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_max_reduce.comp max_reduce.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_neighbor_single.comp neighbor_single.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_pq_display_single.comp pq_display.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_residual_argmax.comp residual_argmax.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_residual_frequency.comp residual_frequency.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_residual_prepare.comp residual_prepare.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_rgb_resize_resident.comp rgb_resize_resident.spv)
    hdrvdp3_compile_resident_shader(hdrvdp3_native_f64_input.comp native_f64_input.spv)

add_custom_target(hdrvdp3-resident-math-shaders
        ALL DEPENDS ${HDRVDP3_RESIDENT_OUTPUTS})

    # Historical shaders reproduced against the accepted runtime.
    find_program(HDRVDP3_GLSLC_EXECUTABLE
        NAMES glslc
        HINTS "$ENV{VULKAN_SDK}/Bin"
        REQUIRED)

    function(hdrvdp3_compile_verified_glslc source_name output_name)
        set(source "${HDRVDP3_RESIDENT_SHADER_DIR}/${source_name}")
        set(output "${HDRVDP3_RUNTIME_DIR}/${output_name}")

        add_custom_command(
            OUTPUT "${output}"
            COMMAND ${CMAKE_COMMAND} -E make_directory
                "${HDRVDP3_RUNTIME_DIR}"
            COMMAND "${HDRVDP3_GLSLC_EXECUTABLE}"
                --target-env=vulkan1.2
                -fshader-stage=compute -O0
                "${source}" -o "${output}"
            DEPENDS "${source}"
            COMMENT "Compiling verified HDR-VDP-3 shader ${output_name}"
            VERBATIM
        )

        set(HDRVDP3_VERIFIED_OUTPUTS
            ${HDRVDP3_VERIFIED_OUTPUTS} "${output}"
            PARENT_SCOPE)
    endfunction()

    hdrvdp3_compile_verified_glslc(hdrvdp3_optical_multiply.comp optical_multiply.spv)
    hdrvdp3_compile_verified_glslc(hdrvdp3_optical_prepare.comp optical_prepare.spv)
    hdrvdp3_compile_verified_glslc(hdrvdp3_optical_finish.comp optical_finish.spv)
    hdrvdp3_compile_verified_glslc(hdrvdp3_optical_fft64.comp optical_fft64.spv)
    hdrvdp3_compile_verified_glslc(hdrvdp3_optical_fft64.comp hdrvdp3_optical_fft64.comp.spv)
    hdrvdp3_compile_verified_glslc(hdrvdp3_adaptation_input_lmsr.comp adaptation_lmsr.spv)
    hdrvdp3_compile_verified_glslc(jnd_single.comp jnd.spv)
    hdrvdp3_compile_verified_glslc(sp0_single_corrdn.comp sp0_corrdn.spv)
    hdrvdp3_compile_verified_glslc(sp0_single_base_mean.comp sp0_base_mean.spv)

    hdrvdp3_compile_verified_glslc(hdrvdp3_adaptation_input_single.comp adaptation.spv)
    hdrvdp3_compile_verified_glslc(hdrvdp3_comparison_single.comp mask.spv)
    hdrvdp3_compile_verified_glslc(hdrvdp3_mutual_single.comp mutual.spv)
    hdrvdp3_compile_verified_glslc(hdrvdp3_padding_single.comp padding.spv)
    hdrvdp3_compile_verified_glslc(hdrvdp3_rgb_projection_2d.comp projection.spv)
    hdrvdp3_compile_verified_glslc(hdrvdp3_comparison_resize.comp resize.spv)

    add_custom_target(hdrvdp3-verified-runtime-shaders
        ALL DEPENDS ${HDRVDP3_VERIFIED_OUTPUTS})

    add_dependencies(IQM hdrvdp3-verified-runtime-shaders)

    # Reproduce the numerically validated FFT runtime.
    set(HDRVDP3_FFT_SOURCE_DIR
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/hdrvdp3/fft")

    set(HDRVDP3_FFT_RUNTIME_DIR
        "${CMAKE_BINARY_DIR}/runtime/fft")

    function(hdrvdp3_compile_verified_fft
             source_name output_name vulkan_target)

        set(source
            "${HDRVDP3_FFT_SOURCE_DIR}/${source_name}")

        set(output
            "${HDRVDP3_FFT_RUNTIME_DIR}/${output_name}")

        set(shader_dependencies "${source}")

        if(source_name STREQUAL "local_adaptation_io.comp")
            list(APPEND shader_dependencies
                "${HDRVDP3_FFT_SOURCE_DIR}/local_adaptation_math.glsl")
        endif()

        add_custom_command(
            OUTPUT "${output}"

            COMMAND ${CMAKE_COMMAND} -E make_directory
                "${HDRVDP3_FFT_RUNTIME_DIR}"

            COMMAND "${HDRVDP3_GLSLC_EXECUTABLE}"
                "--target-env=${vulkan_target}"
                -fshader-stage=compute
                -O0
                "-I${HDRVDP3_FFT_SOURCE_DIR}"
                "${source}"
                -o "${output}"

            DEPENDS ${shader_dependencies}

            COMMENT "Compiling verified HDR-VDP-3 FFT shader ${output_name}"

            VERBATIM
        )

        set(HDRVDP3_VERIFIED_FFT_OUTPUTS
            ${HDRVDP3_VERIFIED_FFT_OUTPUTS}
            "${output}"
            PARENT_SCOPE)
    endfunction()

    hdrvdp3_compile_verified_fft(complex4320_outer.comp complex4320_outer.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(complex_narrowing.comp complex_narrowing.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(fft4320_inverse_gather2.comp fft4320_inverse_gather2.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(fft4320_io.comp fft4320_io.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(fft720.comp fft720_forward.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(fft720_inverse_context.comp fft720_inverse.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(fft7680_gather4.comp fft7680_gather4.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(fft7680_inverse_gather4.comp fft7680_inverse_gather4.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(inplace4320_12.comp inplace4320_12.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(inplace4320_20.comp inplace4320_20.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(inplace4320_9.comp inplace4320_9.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(local_adaptation_fft_io.comp local_adaptation_fft_io.spv vulkan1.0)
    hdrvdp3_compile_verified_fft(local_adaptation_io.comp local_adaptation_io.spv vulkan1.0)
    hdrvdp3_compile_verified_fft(optical_branch_select.comp optical_branch_select.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(optical_io.comp optical_io.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(real4320_outer.comp real4320_outer.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(strided_copy.comp strided_copy.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(t1bv6.comp t1bv6.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(t1fv6.comp t1fv6.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(t3bv16.comp t3bv16.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(t3bv20.comp t3bv20.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(t3fv16.comp t3fv16.spv vulkan1.2)
    hdrvdp3_compile_verified_fft(t3fv20.comp t3fv20.spv vulkan1.2)

    add_custom_target(hdrvdp3-verified-fft-shaders
        ALL
        DEPENDS ${HDRVDP3_VERIFIED_FFT_OUTPUTS})

    add_dependencies(IQM hdrvdp3-verified-fft-shaders)

    # Official HDR-VDP-3 v3.0.7 spectral model data.
    set(HDRVDP3_MODEL_SOURCE_DIR
        "${CMAKE_CURRENT_SOURCE_DIR}/data/hdrvdp3/model")

    set(HDRVDP3_MODEL_RUNTIME_DIR
        "${CMAKE_BINARY_DIR}/runtime/model")

    set(HDRVDP3_MODEL_FILES
        cie_scotopic_lum.txt
        ciexyz31.csv
        emission_spectra_oled.csv
        emission_spectra_led-lcd-srgb.csv
        log_cone_smith_pokorny_1975.csv
    )

    set(HDRVDP3_MODEL_OUTPUTS)

    foreach(model_file IN LISTS HDRVDP3_MODEL_FILES)

        set(model_source
            "${HDRVDP3_MODEL_SOURCE_DIR}/${model_file}")

        set(model_output
            "${HDRVDP3_MODEL_RUNTIME_DIR}/${model_file}")

        add_custom_command(
            OUTPUT "${model_output}"

            COMMAND ${CMAKE_COMMAND} -E make_directory
                "${HDRVDP3_MODEL_RUNTIME_DIR}"

            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${model_source}"
                "${model_output}"

            DEPENDS "${model_source}"

            COMMENT "Packaging HDR-VDP-3 model ${model_file}"

            VERBATIM
        )

        list(APPEND HDRVDP3_MODEL_OUTPUTS
            "${model_output}")

    endforeach()

    add_custom_target(hdrvdp3-model-data
        ALL
        DEPENDS ${HDRVDP3_MODEL_OUTPUTS})

    add_dependencies(IQM hdrvdp3-model-data)





    add_dependencies(IQM hdrvdp3-resident-math-shaders)
endif()
