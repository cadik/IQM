#pragma once
#include <IQM/deepjsd/features.h>
#include <IQM/deepjsd/runtime_counters.h>
#include <IQM/deepjsd/phase1.h>
#include <functional>
#include <vulkan/vulkan_raii.hpp>
#include <vulkan_instance.h>

namespace IQM::DeepJSD {
struct PreparedImage {
    uint32_t width,height,factor,preparedWidth,preparedHeight;
    std::vector<uint8_t> rgb;
    std::vector<float> prepared;
};
PreparedImage prepareImage(const std::filesystem::path& path);
PreparedImage prepareImageCpuReference(const std::filesystem::path& path);

struct PreparedImageGpu {
    uint32_t width,height,factor,preparedWidth,preparedHeight;
    vk::raii::Buffer rgbBuffer{nullptr};
    vk::raii::DeviceMemory rgbMemory{nullptr};
    vk::raii::Buffer preparedBuffer{nullptr};
    vk::raii::DeviceMemory preparedMemory{nullptr};
    uint64_t preparedSizeFloats=0;
};
using MetricTrace=std::function<void(const std::string&,std::span<const float>,const std::vector<uint32_t>&)>;
struct Evaluation {float raw,score;std::array<float,6> layerMeans;uint32_t gpuDispatches;};
class Evaluator {
public:
    Evaluator(Bin::VulkanInstance& instance,const std::filesystem::path& shaders,const std::filesystem::path& model);
    Bin::VulkanInstance& instance() {return instance_;}
    Evaluation evaluate(const PreparedImage& reference,const PreparedImage& distorted,const MetricTrace& trace={});
    void diagnosePreprocessing(const PreparedImage& image,const MetricTrace& trace);
    GpuExecutionCounters counters() const {return counters_;}
    GpuExecutionCounters modelInitializationCounters() const {return modelInitializationCounters_;}
private:
    Bin::VulkanInstance& instance_;
    std::filesystem::path shadersDir_;
    FeatureExtractor features_;
    Phase1 metric_;
    std::vector<float> weights_;
    vk::raii::Buffer weightsGpuBuffer_{nullptr};
    vk::raii::DeviceMemory weightsGpuMemory_{nullptr};
    std::vector<FeatureLayer> layers_;
    GpuExecutionCounters counters_;
    GpuExecutionCounters modelInitializationCounters_;
    PreparedImageGpu prepareImageGpu(const PreparedImage& cpuImage);
};
}
