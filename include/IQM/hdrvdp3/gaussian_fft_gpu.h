#pragma once

#include <memory>
#include <cstdint>
#include <vulkan/vulkan_raii.hpp>

namespace IQM::HDRVDP3 {

class ResidentGaussianFFT64 {
public:
    ResidentGaussianFFT64(
        const vk::raii::Device& device,
        const vk::raii::PhysicalDevice& physical,
        vk::Queue queue,
        vk::CommandPool pool,
        vk::Buffer spectrum,
        uint64_t spectrumBytes,
        unsigned width,
        unsigned height, unsigned paddingMultiplier = 2u);

    ~ResidentGaussianFFT64();

    ResidentGaussianFFT64(
        const ResidentGaussianFFT64&) = delete;

    ResidentGaussianFFT64& operator=(
        const ResidentGaussianFFT64&) = delete;

    void recordForward(vk::CommandBuffer cmd);
    void recordInverse(vk::CommandBuffer cmd);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}