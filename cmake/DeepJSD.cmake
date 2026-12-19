# One library and the existing IQM main/Args/Method/FileMatcher path in both builds.
function(iqm_deepjsd_library)
    if(NOT WIN32)
        message(FATAL_ERROR "DeepJSD currently validates model hashes with Windows BCrypt")
    endif()
    find_package(Vulkan REQUIRED COMPONENTS glslc)
    add_executable(IQM-deepjsd-spirv-controls EXCLUDE_FROM_ALL
        ${PROJECT_SOURCE_DIR}/tools/deepjsd/spirv_controls.cpp)
    target_compile_features(IQM-deepjsd-spirv-controls PRIVATE cxx_std_20)
    add_library(IQM-DeepJSD STATIC
        ${PROJECT_SOURCE_DIR}/src/deepjsd/evaluator.cpp
        ${PROJECT_SOURCE_DIR}/src/deepjsd/image.cpp
        ${PROJECT_SOURCE_DIR}/src/deepjsd/features.cpp
        ${PROJECT_SOURCE_DIR}/src/deepjsd/phase1.cpp)
    add_library(IQM::DeepJSD ALIAS IQM-DeepJSD)
    target_compile_features(IQM-DeepJSD PUBLIC cxx_std_20)
    target_compile_definitions(IQM-DeepJSD PUBLIC VULKAN_HPP_NO_CONSTRUCTORS)
    target_include_directories(IQM-DeepJSD PUBLIC ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/bin/IQM
        PRIVATE ${PROJECT_SOURCE_DIR}/bin/shared ${PROJECT_SOURCE_DIR}/lib/stb)
    target_link_libraries(IQM-DeepJSD PUBLIC Vulkan::Vulkan bcrypt)
    if(TARGET IQM::LibBase)
        target_link_libraries(IQM-DeepJSD PUBLIC IQM::LibBase)
    else()
        target_sources(IQM-DeepJSD PRIVATE ${PROJECT_SOURCE_DIR}/src/base/vulkan_runtime.cpp)
    endif()
    if(MSVC)
        target_compile_options(IQM-DeepJSD PRIVATE /EHsc /fp:strict /utf-8)
    else()
        target_compile_options(IQM-DeepJSD PRIVATE -ffp-contract=off)
    endif()
    set(outputs)
    foreach(stage preprocess convolution relu pool_square pool_filter pool_finish pad softmax kl_terms distance mean aggregate)
        set(out "${PROJECT_BINARY_DIR}/deepjsd-shaders/${stage}.spv")
        add_custom_command(OUTPUT "${out}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/deepjsd-shaders"
            COMMAND "${Vulkan_GLSLC_EXECUTABLE}" --target-env=vulkan1.2 -O0
                "${PROJECT_SOURCE_DIR}/shaders/deepjsd/${stage}.comp" -o "${out}.raw.spv"
            COMMAND $<TARGET_FILE:IQM-deepjsd-spirv-controls> "${out}.raw.spv" "${out}"
            DEPENDS "${PROJECT_SOURCE_DIR}/shaders/deepjsd/${stage}.comp" "${PROJECT_SOURCE_DIR}/shaders/deepjsd/dispatch.glsl"
                "${PROJECT_SOURCE_DIR}/shaders/deepjsd/common.glsl"
                "${PROJECT_SOURCE_DIR}/shaders/deepjsd/reference_exp.glsl"
                "${PROJECT_SOURCE_DIR}/shaders/deepjsd/reference_log.glsl"
                "${PROJECT_SOURCE_DIR}/shaders/deepjsd/reference_tensor_log.glsl"
                "${PROJECT_SOURCE_DIR}/shaders/deepjsd/reference_divide.glsl"
                "${PROJECT_SOURCE_DIR}/shaders/deepjsd/reference_sqrt.glsl"
                "${PROJECT_SOURCE_DIR}/shaders/deepjsd/reference_float_pair.glsl"
                IQM-deepjsd-spirv-controls VERBATIM)
        list(APPEND outputs "${out}")
    endforeach()
    add_custom_target(IQM-deepjsd-shaders DEPENDS ${outputs})
endfunction()

function(iqm_deepjsd_cli)
    target_sources(IQM PRIVATE ${PROJECT_SOURCE_DIR}/bin/shared/wrappers/deepjsd.cpp)
    target_include_directories(IQM PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/lib/stb)
    target_compile_definitions(IQM PRIVATE COMPILE_DEEPJSD=1)
    target_link_libraries(IQM IQM::DeepJSD)
    add_dependencies(IQM IQM-deepjsd-shaders)
    if(MSVC)
        target_compile_options(IQM PRIVATE /EHsc /utf-8)
    endif()
endfunction()
