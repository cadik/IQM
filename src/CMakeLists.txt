add_subdirectory(base)

if(SSIM)
    add_subdirectory(ssim)
endif()

if(SVD)
    add_subdirectory(svd)
endif()

if(FSIM)
    add_subdirectory(fsim)
endif()

if(FLIP)
    add_subdirectory(flip)
endif()

if(PSNR)
    add_subdirectory(psnr)
endif()

if(LPIPS)
    add_subdirectory(lpips)
endif()
