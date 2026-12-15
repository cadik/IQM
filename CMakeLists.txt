cmake_minimum_required(VERSION 3.29)
project(IQM LANGUAGES CXX)

# option only ever useful for debugging/visualization of intermediate results
option(ENABLE_RENDERDOC "Enable RenderDoc capture support" OFF)

# options for methods
option(SSIM "Compile SSIM Metric" OFF)
option(SVD "Compile SVD Metric" OFF)
option(FSIM "Compile FSIM Metric" OFF)
option(FLIP "Compile FLIP Metric" OFF)
option(PSNR "Compile PSNR Metric" OFF)
option(LPIPS "Compile LPIPS Metric" OFF)
option(DEEPJSD "Compile DeepJSD Metric (Windows, pinned VGG19 export)" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DVULKAN_HPP_NO_CONSTRUCTORS")
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(LIBRARY_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/lib)
set(PROFILE_NAME ${PROJECT_NAME}-profile)

add_subdirectory(src)
if(DEEPJSD)
    include(cmake/DeepJSD.cmake)
    iqm_deepjsd_library()
endif()
add_subdirectory(bin)
if(DEEPJSD)
    iqm_deepjsd_cli()
endif()
