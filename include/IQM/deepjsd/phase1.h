#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <vector>
#include <vulkan/vulkan_raii.hpp>
#include <vulkan_instance.h>

namespace IQM::DeepJSD {
struct Shape { uint32_t channels, height, width; };
struct LayerTensorGpu {
    std::string name;
    uint32_t offset_elements;
    uint32_t count_elements;
};
struct LayerResultGpu {
    Shape padded;
    vk::raii::Buffer buffer;
    vk::raii::DeviceMemory memory;
    uint64_t bytes;
    std::vector<LayerTensorGpu> tensors;
};
class Phase1 {
public:
    Phase1(Bin::VulkanInstance& instance, std::filesystem::path shaderDirectory);
    Bin::VulkanInstance& instance() {return instance_;}
    LayerResultGpu evaluate(Shape shape,
                            vk::Buffer xBuffer,uint32_t xOffset,
                            vk::Buffer yBuffer,uint32_t yOffset);
    float reduceMean(std::span<const float> values);
    std::vector<float> dispatchProbe(uint32_t count,std::array<uint32_t,3> limits={});
    std::array<float,2> aggregate(vk::Buffer meansBuffer,uint32_t meansOffset,uint32_t count);
    std::vector<float> numericProbe(std::span<const float> packed,uint32_t columns);
private:
    Bin::VulkanInstance& instance_;
    std::filesystem::path shaders_;
};
}
