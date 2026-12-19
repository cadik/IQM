#pragma once
#include <array>
#include <filesystem>
#include <span>
#include <string>
#include <vector>
#include <vulkan/vulkan_raii.hpp>
#include <vulkan_instance.h>

namespace IQM::DeepJSD {
struct FeatureShape {uint32_t batch,channels,height,width;};
struct FeatureLayer {uint32_t index,inputChannels,outputChannels,weightOffset,biasOffset;};
struct FeatureTensorGpu {
    std::string name;
    FeatureShape shape;
    uint32_t offset_elements;
    uint32_t count_elements;
};
struct FeatureResultGpu {
    vk::raii::Buffer buffer;
    vk::raii::DeviceMemory memory;
    uint32_t dispatches;
    uint64_t bufferSizeBytes;
    std::vector<FeatureTensorGpu> tensors;
};
class FeatureExtractor {
public:
    FeatureExtractor(Bin::VulkanInstance& instance,std::filesystem::path shaders);
    Bin::VulkanInstance& instance() {return instance_;}
    FeatureResultGpu extract(vk::Buffer inputBuffer,uint64_t inputOffset,
                             FeatureShape shape,
                             vk::Buffer weightsBuffer,
                             std::span<const FeatureLayer> layers,bool traceAll=false);
    FeatureResultGpu unary(vk::Buffer inputBuffer,uint64_t inputOffset,
                           FeatureShape shape,bool pooling);
    static const std::array<std::string,6> featureNames;
private:
    Bin::VulkanInstance& instance_;
    std::filesystem::path shaders_;
};
}
