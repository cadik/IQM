#include <IQM/deepjsd/evaluator.h>
#include <IQM/deepjsd/dispatch.h>
#include <IQM/base/vulkan_runtime.h>
#include <array>
#include <bit>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#ifdef MemoryBarrier
#undef MemoryBarrier
#endif
#include <vulkan/vulkan_raii.hpp>
#include <vulkan_res.h>
#include <stb_image.h>
#ifdef MemoryBarrier
#undef MemoryBarrier
#endif

namespace IQM::DeepJSD {
static_assert(std::endian::native==std::endian::little);
namespace {
std::string sha256(std::span<const float> values) {
    BCRYPT_ALG_HANDLE algorithm=nullptr;BCRYPT_HASH_HANDLE hash=nullptr;
    auto check=[](NTSTATUS status){if(status<0) throw std::runtime_error("Windows SHA256 operation failed");};
    check(BCryptOpenAlgorithmProvider(&algorithm,BCRYPT_SHA256_ALGORITHM,nullptr,0));
    std::vector<unsigned char> object;
    try {
        DWORD bytes=0,length=0;check(BCryptGetProperty(algorithm,BCRYPT_OBJECT_LENGTH,reinterpret_cast<PUCHAR>(&length),sizeof(length),&bytes,0));
        object.resize(length);std::array<unsigned char,32> digest{};
        check(BCryptCreateHash(algorithm,&hash,object.data(),length,nullptr,0,0));
        check(BCryptHashData(hash,reinterpret_cast<PUCHAR>(const_cast<float*>(values.data())),ULONG(values.size_bytes()),0));
        check(BCryptFinishHash(hash,digest.data(),DWORD(digest.size()),0));
        BCryptDestroyHash(hash);hash=nullptr;BCryptCloseAlgorithmProvider(algorithm,0);algorithm=nullptr;
        std::ostringstream text;text<<std::hex<<std::setfill('0');for(auto c:digest) text<<std::setw(2)<<unsigned(c);return text.str();
    }catch(...) {if(hash) BCryptDestroyHash(hash);if(algorithm) BCryptCloseAlgorithmProvider(algorithm,0);throw;}
}
std::vector<uint32_t> loadShader(const std::filesystem::path& path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    auto bytes=f.tellg();
    if(bytes<=0 || bytes%4) throw std::runtime_error("Invalid shader: "+path.string());
    std::vector<uint32_t> code(size_t(bytes)/4); f.seekg(0);
    f.read(reinterpret_cast<char*>(code.data()),bytes);
    if(!f || code[0]!=0x07230203u) throw std::runtime_error("Invalid SPIR-V");
    return code;
}
struct GpuBuffer {
    vk::raii::Buffer buffer;
    vk::raii::DeviceMemory memory;
    uint64_t bytes;
};
GpuBuffer createGpuBuffer(const vk::raii::Device& device, const vk::raii::PhysicalDevice& physicalDevice, uint64_t bytes,
                          vk::BufferUsageFlags usage, vk::MemoryPropertyFlags memProps, const void* data=nullptr,
                          RuntimeBatch* measurement=nullptr,UploadCategory category=UploadCategory::Intermediate) {
    if(bytes==0) return {vk::raii::Buffer{nullptr},vk::raii::DeviceMemory{nullptr},0};
    if(bytes>std::numeric_limits<unsigned>::max() ||
       bytes>physicalDevice.getProperties().limits.maxStorageBufferRange)
        throw std::runtime_error("Buffer exceeds device limits");
    auto allocation=Bin::VulkanResource::createBuffer(device,physicalDevice,unsigned(bytes),usage,memProps);
    auto& buffer=allocation.first; auto& memory=allocation.second; buffer.bindMemory(memory,0);
    if(data) {
        auto* mapped=static_cast<uint8_t*>(memory.mapMemory(0,bytes));
        std::memcpy(mapped,data,size_t(bytes));
        if(!measurement)throw std::logic_error("Missing upload measurement context");
        measurement->upload(bytes,category);
        memory.unmapMemory();
    }
    return {std::move(buffer),std::move(memory),bytes};
}
GpuBuffer uploadDeviceLocal(Bin::VulkanInstance& instance, std::span<const uint8_t> bytes, vk::BufferUsageFlags usage,UploadCategory category) {
    RuntimeBatch measurement;
    const auto& device=*instance.device(); const auto& phys=*instance.physicalDevice();
    auto staging=createGpuBuffer(device,phys,bytes.size(),vk::BufferUsageFlagBits::eTransferSrc,
        vk::MemoryPropertyFlagBits::eHostVisible|vk::MemoryPropertyFlagBits::eHostCoherent,bytes.data(),&measurement,category);
    auto dst=createGpuBuffer(device,phys,bytes.size(),usage|vk::BufferUsageFlagBits::eTransferDst,vk::MemoryPropertyFlagBits::eDeviceLocal);
    auto cmdBufs=vk::raii::CommandBuffers{device,vk::CommandBufferAllocateInfo{.commandPool=**instance.commandPool,.commandBufferCount=1}};
    auto& cmd=cmdBufs[0];
    cmd.begin(vk::CommandBufferBeginInfo{.flags=vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    cmd.copyBuffer(*staging.buffer,*dst.buffer,vk::BufferCopy{.srcOffset=0,.dstOffset=0,.size=bytes.size()});
    measurement.stagingCopy(bytes.size());
    vk::MemoryBarrier after{.srcAccessMask=vk::AccessFlagBits::eTransferWrite,.dstAccessMask=vk::AccessFlagBits::eShaderRead};
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,vk::PipelineStageFlagBits::eComputeShader,{},{after},{},{});
    cmd.end();
    vk::raii::Fence fence(device,vk::FenceCreateInfo{}); vk::CommandBuffer rawCmd=*cmd;
    instance.queue()->submit(vk::SubmitInfo{.commandBufferCount=1,.pCommandBuffers=&rawCmd},fence); instance.waitForFence(fence);
    measurement.completeAfterFence();
    return dst;
}
// Diagnostic-only transfer. Called exclusively when a nonempty trace is supplied.
std::vector<float> diagnosticReadback(Bin::VulkanInstance& instance,vk::Buffer source,uint64_t bytes,bool means=false) {
    RuntimeBatch measurement;
    auto staging=createGpuBuffer(*instance.device(),*instance.physicalDevice(),bytes,
        vk::BufferUsageFlagBits::eTransferDst,vk::MemoryPropertyFlagBits::eHostVisible|vk::MemoryPropertyFlagBits::eHostCoherent);
    auto commands=vk::raii::CommandBuffers{*instance.device(),vk::CommandBufferAllocateInfo{.commandPool=**instance.commandPool,.commandBufferCount=1}};
    auto& cmd=commands[0];cmd.begin(vk::CommandBufferBeginInfo{.flags=vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    vk::MemoryBarrier before{.srcAccessMask=vk::AccessFlagBits::eShaderWrite|vk::AccessFlagBits::eTransferWrite,.dstAccessMask=vk::AccessFlagBits::eTransferRead};
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,vk::PipelineStageFlagBits::eTransfer,{},{before},{},{});
    cmd.copyBuffer(source,*staging.buffer,vk::BufferCopy{.srcOffset=0,.dstOffset=0,.size=bytes});measurement.deviceReadbackCopy(bytes);
    vk::MemoryBarrier after{.srcAccessMask=vk::AccessFlagBits::eTransferWrite,.dstAccessMask=vk::AccessFlagBits::eHostRead};
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,vk::PipelineStageFlagBits::eHost,{},{after},{},{});
    cmd.end();vk::raii::Fence fence(*instance.device(),vk::FenceCreateInfo{});vk::CommandBuffer raw=*cmd;
    instance.queue()->submit(vk::SubmitInfo{.commandBufferCount=1,.pCommandBuffers=&raw},fence);instance.waitForFence(fence);
    std::vector<float> values(bytes/4);const void* mapped=staging.memory.mapMemory(0,bytes);
    std::memcpy(values.data(),mapped,size_t(bytes));staging.memory.unmapMemory();
    measurement.hostReadback(bytes,means?ReadbackCategory::LayerMean:ReadbackCategory::Intermediate);measurement.completeAfterFence();return values;
}
void runPreprocess(Bin::VulkanInstance& instance, const std::filesystem::path& shadersDir,
                   vk::Buffer rgbBuffer, vk::Buffer outBuffer,
                   uint32_t width,uint32_t height,uint32_t factor,
                   uint32_t preparedWidth,uint32_t preparedHeight) {
    RuntimeBatch measurement;
    const auto& device=*instance.device();
    auto code=loadShader(shadersDir/"preprocess.spv");
    auto module=GPU::VulkanRuntime::createShaderModule(device,code);
    auto setLayout=GPU::VulkanRuntime::createDescLayout(device,{
        {vk::DescriptorType::eStorageBuffer,1},
        {vk::DescriptorType::eStorageBuffer,1},
        {vk::DescriptorType::eStorageBuffer,1},
        {vk::DescriptorType::eStorageBuffer,1}});
    auto layout=GPU::VulkanRuntime::createPipelineLayout(device,{*setLayout},GPU::VulkanRuntime::createPushConstantRange(sizeof(uint32_t)*6));
    auto pipeline=GPU::VulkanRuntime::createComputePipeline(device,module,layout);
    auto pool=GPU::VulkanRuntime::createDescPool(device,1,{{vk::DescriptorType::eStorageBuffer,4}});
    vk::DescriptorSetLayout rawLayout=*setLayout;
    auto sets=vk::raii::DescriptorSets(device,vk::DescriptorSetAllocateInfo{.descriptorPool=*pool,.descriptorSetCount=1,.pSetLayouts=&rawLayout});
    const uint64_t outCount=uint64_t(3)*preparedWidth*preparedHeight;
    std::array<std::vector<vk::DescriptorBufferInfo>,4> infos;
    infos[0].push_back({rgbBuffer,0,uint64_t(3)*width*height*4});
    infos[1].push_back({outBuffer,0,outCount*4});
    infos[2].push_back({outBuffer,0,outCount*4});
    infos[3].push_back({outBuffer,0,outCount*4});
    std::vector<vk::WriteDescriptorSet> writes;
    writes.push_back(GPU::VulkanRuntime::createWriteSet(*sets[0],0,infos[0]));
    writes.push_back(GPU::VulkanRuntime::createWriteSet(*sets[0],1,infos[1]));
    writes.push_back(GPU::VulkanRuntime::createWriteSet(*sets[0],2,infos[2]));
    writes.push_back(GPU::VulkanRuntime::createWriteSet(*sets[0],3,infos[3]));
    device.updateDescriptorSets(writes,{});
    auto cmdBufs=vk::raii::CommandBuffers{device,vk::CommandBufferAllocateInfo{.commandPool=**instance.commandPool,.commandBufferCount=1}};
    auto& cmd=cmdBufs[0];
    cmd.begin(vk::CommandBufferBeginInfo{.flags=vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    std::array<uint32_t,6> push{width,height,factor,preparedWidth,preparedHeight,uint32_t(outCount)};
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute,*pipeline);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute,*layout,0,{*sets[0]}, {});
    cmd.pushConstants<uint32_t>(*layout,vk::ShaderStageFlagBits::eCompute,0,push);
    uint32_t groups=(uint32_t(outCount)+63)/64;
    auto limits=instance.physicalDevice()->getProperties().limits.maxComputeWorkGroupCount;
    auto grid=IQM::DeepJSD::dispatchGrid(groups,{limits[0],limits[1],limits[2]});
    cmd.dispatch(grid[0],grid[1],grid[2]);
    measurement.dispatch(DispatchCategory::Preprocessing);
    vk::MemoryBarrier after{.srcAccessMask=vk::AccessFlagBits::eShaderWrite,.dstAccessMask=vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite};
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,vk::PipelineStageFlagBits::eComputeShader,{},{after},{},{});
    cmd.end();
    vk::raii::Fence fence(device,vk::FenceCreateInfo{});
    vk::CommandBuffer rawCmd=*cmd;
    instance.queue()->submit(vk::SubmitInfo{.commandBufferCount=1,.pCommandBuffers=&rawCmd},fence);
    instance.waitForFence(fence);
    measurement.completeAfterFence();
}
}
Evaluator::Evaluator(Bin::VulkanInstance& instance,const std::filesystem::path& shaders,const std::filesystem::path& model)
    :instance_(instance),shadersDir_(shaders),features_(instance,shaders),metric_(instance,shaders) {
    GpuExecutionCounters initialization;
    RuntimeCounterScope initializationScope(initialization);
    std::ifstream f(model/"weights.f32",std::ios::binary|std::ios::ate);
    if(!f || f.tellg()!=80097536) throw std::runtime_error("Wrong packed VGG19 model size");
    weights_.resize(20024384);f.seekg(0);f.read(reinterpret_cast<char*>(weights_.data()),80097536);
    if(!f || sha256(weights_)!="67f683396338584858049cc98ada0572672670ec5e9665e201caa2608ff45a58")
        throw std::runtime_error("Packed VGG19 SHA256 does not match pinned official export");
    const std::array<uint32_t,16> indices{0,2,5,7,10,12,14,16,19,21,23,25,28,30,32,34};
    const std::array<uint32_t,16> channels{64,64,128,128,256,256,256,256,512,512,512,512,512,512,512,512};
    std::ifstream manifest(model/"layers.tsv");uint32_t offset=0,previous=3;
    for(size_t i=0;i<indices.size();i++) {
        FeatureLayer layer{};
        if(!(manifest>>layer.index>>layer.inputChannels>>layer.outputChannels>>layer.weightOffset>>layer.biasOffset))
            throw std::runtime_error("Incomplete VGG19 layer table");
        uint32_t bias=offset+previous*channels[i]*9;
        if(layer.index!=indices[i] || layer.inputChannels!=previous || layer.outputChannels!=channels[i] || layer.weightOffset!=offset || layer.biasOffset!=bias)
            throw std::runtime_error("VGG19 layer table differs from canonical export ordering");
        layers_.push_back(layer);offset=bias+channels[i];previous=channels[i];
    }
    std::string extra;if(manifest>>extra) throw std::runtime_error("Extra layer table records");
    auto w=uploadDeviceLocal(instance_, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(weights_.data()), weights_.size()*4), vk::BufferUsageFlagBits::eStorageBuffer,UploadCategory::Model);
    weightsGpuBuffer_=std::move(w.buffer); weightsGpuMemory_=std::move(w.memory);
    initialization.completed=true;modelInitializationCounters_=initialization;
}
PreparedImageGpu Evaluator::prepareImageGpu(const PreparedImage& cpuImage) {
    PreparedImageGpu image{};image.width=cpuImage.width;image.height=cpuImage.height;
    image.factor=cpuImage.factor;image.preparedWidth=cpuImage.preparedWidth;image.preparedHeight=cpuImage.preparedHeight;
    std::vector<uint32_t> rgbPacked(cpuImage.rgb.begin(), cpuImage.rgb.end());
    auto rgbGpu=uploadDeviceLocal(instance_, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(rgbPacked.data()), rgbPacked.size()*4), vk::BufferUsageFlagBits::eStorageBuffer,UploadCategory::InputRgb);
    image.rgbBuffer=std::move(rgbGpu.buffer); image.rgbMemory=std::move(rgbGpu.memory);
    uint64_t preparedFloats=uint64_t(3)*cpuImage.preparedHeight*cpuImage.preparedWidth;
    auto preparedGpu=createGpuBuffer(*instance_.device(),*instance_.physicalDevice(),preparedFloats*4,
        vk::BufferUsageFlagBits::eStorageBuffer|vk::BufferUsageFlagBits::eTransferSrc,
        vk::MemoryPropertyFlagBits::eDeviceLocal);
    image.preparedBuffer=std::move(preparedGpu.buffer); image.preparedMemory=std::move(preparedGpu.memory);
    image.preparedSizeFloats=preparedFloats;
    runPreprocess(instance_, shadersDir_, *image.rgbBuffer, *image.preparedBuffer,
        image.width,image.height,image.factor,image.preparedWidth,image.preparedHeight);
    return image;
}
void Evaluator::diagnosePreprocessing(const PreparedImage& image,const MetricTrace& trace) {
    if(!trace)throw std::runtime_error("Preprocessing diagnostics require trace");
    counters_={};GpuExecutionCounters measured;RuntimeCounterScope scope(measured);measured.diagnosticTraceEnabled=true;
    auto gpu=prepareImageGpu(image);auto values=diagnosticReadback(instance_,*gpu.preparedBuffer,gpu.preparedSizeFloats*4);
    trace("prepared",values,{1,3,image.preparedHeight,image.preparedWidth});measured.completed=true;counters_=measured;
}
Evaluation Evaluator::evaluate(const PreparedImage& reference,const PreparedImage& distorted,const MetricTrace& trace) {
    counters_ = GpuExecutionCounters{};
    GpuExecutionCounters measured=activeRuntimeCounters?*activeRuntimeCounters:GpuExecutionCounters{};
    RuntimeCounterScope evaluationScope(measured);
    measured.diagnosticTraceEnabled=static_cast<bool>(trace);
    FeatureShape shape{1,3,reference.preparedHeight,reference.preparedWidth};
    if(shape.height!=distorted.preparedHeight || shape.width!=distorted.preparedWidth)
        throw std::runtime_error("Reference and distorted dimensions must match");
    auto refGpu=prepareImageGpu(reference);
    auto distGpu=prepareImageGpu(distorted);
    if(trace) {
        auto x=diagnosticReadback(instance_,*refGpu.preparedBuffer,refGpu.preparedSizeFloats*4);
        auto y=diagnosticReadback(instance_,*distGpu.preparedBuffer,distGpu.preparedSizeFloats*4);
        trace("prepared_x",x,{1,3,shape.height,shape.width});trace("prepared_y",y,{1,3,shape.height,shape.width});
    }
    auto xResult=features_.extract(*refGpu.preparedBuffer, 0, shape, *weightsGpuBuffer_, layers_, false);
    auto yResult=features_.extract(*distGpu.preparedBuffer, 0, shape, *weightsGpuBuffer_, layers_, false);
    if(trace) {
        for(const auto* result:{&xResult,&yResult}) {
            auto values=diagnosticReadback(instance_,*result->buffer,result->bufferSizeBytes);
            for(size_t k=0;k<result->tensors.size();++k) {const auto& t=result->tensors[k];
                trace(std::string(result==&xResult?"feature_x_":"feature_y_")+std::to_string(k),
                    std::span<const float>(values).subspan(t.offset_elements,t.count_elements),{t.shape.batch,t.shape.channels,t.shape.height,t.shape.width});
            }
        }
    }
    auto meansGpu=createGpuBuffer(*instance_.device(),*instance_.physicalDevice(),6*4,
        vk::BufferUsageFlagBits::eStorageBuffer|vk::BufferUsageFlagBits::eTransferSrc|vk::BufferUsageFlagBits::eTransferDst,
        vk::MemoryPropertyFlagBits::eDeviceLocal);
    auto cmdBufs=vk::raii::CommandBuffers{*instance_.device(),vk::CommandBufferAllocateInfo{.commandPool=**instance_.commandPool,.commandBufferCount=1}};
    auto& cmd=cmdBufs[0]; cmd.begin(vk::CommandBufferBeginInfo{.flags=vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    RuntimeBatch meanCopies;
    std::array<float,6> layerMeans{};
    std::vector<LayerResultGpu> layerResults;
    layerResults.reserve(6);
    for(size_t k=0;k<6;k++) {
        uint32_t xOff=0,yOff=0; bool foundX=false,foundY=false;
        for(const auto& t:xResult.tensors) {if(t.name==FeatureExtractor::featureNames[k]){xOff=t.offset_elements;foundX=true;break;}}
        for(const auto& t:yResult.tensors) {if(t.name==FeatureExtractor::featureNames[k]){yOff=t.offset_elements;foundY=true;break;}}
        if(!foundX || !foundY) throw std::runtime_error("Feature "+std::string(FeatureExtractor::featureNames[k])+" not found");
        FeatureShape fs=xResult.tensors[k].shape;
        auto layerResult=metric_.evaluate({fs.channels,fs.height,fs.width}, *xResult.buffer, xOff, *yResult.buffer, yOff);
        if(trace) {
            auto values=diagnosticReadback(instance_,*layerResult.buffer,layerResult.bytes);
            const uint32_t m=fs.channels*layerResult.padded.height*layerResult.padded.width/64;
            for(const auto& t:layerResult.tensors) {
                std::vector<uint32_t> dims;
                if(t.name=="padded_x" || t.name=="padded_y")dims={1,fs.channels,layerResult.padded.height,layerResult.padded.width};
                else if(t.name=="p" || t.name=="q" || t.name=="log_mean" || t.name=="kl_p" || t.name=="kl_q")dims={64,m};
                else dims={t.count_elements};
                trace("layer"+std::to_string(k)+"_"+t.name,std::span<const float>(values).subspan(t.offset_elements,t.count_elements),dims);
            }
        }
        uint32_t meanOff=0; for(const auto& t:layerResult.tensors) {if(t.name=="mean"){meanOff=t.offset_elements;break;}}
        cmd.copyBuffer(*layerResult.buffer,*meansGpu.buffer,vk::BufferCopy{.srcOffset=uint64_t(meanOff)*4,.dstOffset=uint64_t(k)*4,.size=4});
        meanCopies.gpuCopy(sizeof(float));
        vk::MemoryBarrier mb{.srcAccessMask=vk::AccessFlagBits::eTransferWrite,.dstAccessMask=vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eTransferRead};
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,vk::PipelineStageFlagBits::eComputeShader|vk::PipelineStageFlagBits::eTransfer,{},{mb},{},{});
        layerMeans[k]=std::numeric_limits<float>::quiet_NaN();
        layerResults.push_back(std::move(layerResult));
    }
    cmd.end(); vk::raii::Fence fence(*instance_.device(),vk::FenceCreateInfo{}); vk::CommandBuffer rawCmd=*cmd;
    instance_.queue()->submit(vk::SubmitInfo{.commandBufferCount=1,.pCommandBuffers=&rawCmd},fence); instance_.waitForFence(fence);
    meanCopies.completeAfterFence();
    if(trace) {auto means=diagnosticReadback(instance_,*meansGpu.buffer,6*4,true);trace("layer_means",means,{6});}
    auto score=metric_.aggregate(*meansGpu.buffer, 0, 6);
    if(!std::isfinite(score[0]) || !std::isfinite(score[1]))throw std::runtime_error("DeepJSD returned a nonfinite result");
    if(trace)trace("raw_score",score,{2});
    measured.completed=true;counters_=measured;
    Evaluation result{}; result.raw=score[0]; result.score=score[1];
    result.layerMeans=layerMeans;
    result.gpuDispatches=uint32_t(counters_.totalGpuDispatches);


    return result;
}
}
