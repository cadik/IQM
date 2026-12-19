#include <IQM/deepjsd/features.h>
#include <IQM/deepjsd/runtime_counters.h>
#include <IQM/deepjsd/dispatch.h>
#include <IQM/base/vulkan_runtime.h>
#include <vulkan_res.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>

namespace IQM::DeepJSD {
const std::array<std::string,6> FeatureExtractor::featureNames{"input","relu3","relu8","relu17","relu26","relu35"};
namespace {
using GPU::VulkanRuntime;
struct Push {uint32_t n,ci,co,h,w,count;};
static_assert(sizeof(Push)==24);
struct Op {std::string name,shader;FeatureShape in,out;uint32_t weight=0,bias=0;};
uint32_t count(FeatureShape s) {
    uint64_t value=1;
    for(uint32_t n:{s.batch,s.channels,s.height,s.width}) {
        if(!n || value>uint64_t(std::numeric_limits<uint32_t>::max()/4)/n) throw std::runtime_error("Feature shape overflow/zero");
        value*=n;
    }
    return uint32_t(value);
}
std::vector<uint32_t> code(const std::filesystem::path& p) {
    std::ifstream f(p,std::ios::binary|std::ios::ate);auto bytes=f.tellg();
    if(bytes<=0 || bytes%4) throw std::runtime_error("Invalid feature shader");
    std::vector<uint32_t> words(size_t(bytes)/4);f.seekg(0);f.read(reinterpret_cast<char*>(words.data()),bytes);
    if(!f || words[0]!=0x07230203u) throw std::runtime_error("Invalid feature SPIR-V");return words;
}
void addPool(std::vector<Op>& ops,FeatureShape& shape,const std::string& label) {
    ops.push_back({label+"_square","pool_square",shape,shape});
    auto reduced=shape;reduced.height=(shape.height+1)/2;reduced.width=(shape.width+1)/2;
    ops.push_back({label+"_filter","pool_filter",shape,reduced});
    ops.push_back({label,"pool_finish",reduced,reduced});shape=reduced;
}
FeatureResultGpu run(Bin::VulkanInstance& instance,const std::filesystem::path& shaders,
                   FeatureShape inputShape,
                   vk::Buffer inputBuffer,uint64_t inputOffset,
                   vk::Buffer weightsBuffer,
                   const std::vector<Op>& ops,bool traceAll) {
    RuntimeBatch measurement;measurement.events.diagnosticTraceEnabled=traceAll;
    const auto& device=*instance.device();const auto limits=instance.physicalDevice()->getProperties().limits;
    uint32_t inputCount=count(inputShape);uint32_t maximum=inputCount;uint64_t totalOutput=0;
    std::vector<bool> capture;
    for(const auto& op:ops) {
        auto n=count(op.out);maximum=std::max(maximum,n);
        bool take=traceAll || std::find(FeatureExtractor::featureNames.begin(),FeatureExtractor::featureNames.end(),op.name)!=FeatureExtractor::featureNames.end();
        capture.push_back(take);if(take) totalOutput+=n;
        if(op.shader=="convolution") {
            uint64_t wc=uint64_t(op.out.channels)*op.in.channels*9;
            if(op.weight>std::numeric_limits<uint32_t>::max() || wc>std::numeric_limits<uint32_t>::max()-op.weight || op.bias>std::numeric_limits<uint32_t>::max() || op.out.channels>std::numeric_limits<uint32_t>::max()-op.bias)
                throw std::runtime_error("Feature weight offsets exceed packed data");
            if((uint64_t(op.weight)*4)%limits.minStorageBufferOffsetAlignment || (uint64_t(op.bias)*4)%limits.minStorageBufferOffsetAlignment)
                throw std::runtime_error("Unaligned exported convolution offset");
        }
    }
    totalOutput+=inputCount;
    if(uint64_t(maximum)*4>limits.maxStorageBufferRange || totalOutput>std::numeric_limits<uint32_t>::max()/4)
        throw std::runtime_error("Feature buffer limit exceeded");
    auto allocate=[&](uint64_t words,vk::BufferUsageFlags flags,vk::MemoryPropertyFlags mem) {
        if(!words || words>std::numeric_limits<unsigned>::max()/4) throw std::runtime_error("Feature allocation overflow");
        auto pair=Bin::VulkanResource::createBuffer(device,*instance.physicalDevice(),unsigned(words*4),flags,mem);
        pair.first.bindMemory(pair.second,0);
        return pair;
    };
    const auto storage=vk::BufferUsageFlagBits::eStorageBuffer|vk::BufferUsageFlagBits::eTransferSrc|vk::BufferUsageFlagBits::eTransferDst;
    const auto dev=vk::MemoryPropertyFlagBits::eDeviceLocal;
    auto scratch0=allocate(maximum,storage,dev);
    auto scratch1=allocate(maximum,storage,dev);
    auto output=allocate(totalOutput,storage,dev);
    const std::array<float,9> coefficients{1.f/16,2.f/16,1.f/16,2.f/16,4.f/16,2.f/16,1.f/16,2.f/16,1.f/16};
    const std::array<float,1> z{0.f};
    auto kernel=allocate(9,vk::BufferUsageFlagBits::eStorageBuffer|vk::BufferUsageFlagBits::eTransferDst,dev);
    auto zero=allocate(1,vk::BufferUsageFlagBits::eStorageBuffer|vk::BufferUsageFlagBits::eTransferDst,dev);
    auto staging=allocate(9,vk::BufferUsageFlagBits::eTransferSrc,vk::MemoryPropertyFlagBits::eHostVisible|vk::MemoryPropertyFlagBits::eHostCoherent);
    auto* sm=static_cast<float*>(staging.second.mapMemory(0,9*4));
    std::memcpy(sm,coefficients.data(),9*4);
    measurement.upload(coefficients.size()*sizeof(float),UploadCategory::FixedParameter);
    staging.second.unmapMemory();
    auto setLayout=VulkanRuntime::createDescLayout(device,{
        {vk::DescriptorType::eStorageBuffer,1},{vk::DescriptorType::eStorageBuffer,1},
        {vk::DescriptorType::eStorageBuffer,1},{vk::DescriptorType::eStorageBuffer,1}});
    auto layout=VulkanRuntime::createPipelineLayout(device,{*setLayout},VulkanRuntime::createPushConstantRange(sizeof(Push)));
    std::map<std::string,vk::raii::ShaderModule> modules;std::map<std::string,vk::raii::Pipeline> pipelines;
    for(const auto& op:ops) if(!pipelines.contains(op.shader)) {
        modules.emplace(op.shader,VulkanRuntime::createShaderModule(device,code(shaders/(op.shader+".spv"))));
        pipelines.emplace(op.shader,VulkanRuntime::createComputePipeline(device,modules.at(op.shader),layout));
    }
    auto pool=VulkanRuntime::createDescPool(device,uint32_t(ops.size()),{{vk::DescriptorType::eStorageBuffer,uint32_t(ops.size()*4)}});
    std::vector<vk::DescriptorSetLayout> rawLayouts(ops.size(),*setLayout);
    auto sets=vk::raii::DescriptorSets(device,vk::DescriptorSetAllocateInfo{.descriptorPool=*pool,.descriptorSetCount=uint32_t(ops.size()),.pSetLayouts=rawLayouts.data()});
    for(size_t i=0;i<ops.size();i++) {
        const auto& op=ops[i];bool conv=op.shader=="convolution";
        std::array<std::vector<vk::DescriptorBufferInfo>,4> infos;
        infos[0].push_back({(i%2==0)?scratch0.first:scratch1.first,0,uint64_t(count(op.in))*4});
        infos[1].push_back({conv?weightsBuffer:kernel.first,conv?uint64_t(op.weight)*4:0,conv?uint64_t(op.out.channels)*op.in.channels*9*4:36});
        infos[2].push_back({conv?weightsBuffer:zero.first,conv?uint64_t(op.bias)*4:0,conv?uint64_t(op.out.channels)*4:4});
        infos[3].push_back({(i%2==0)?scratch1.first:scratch0.first,0,uint64_t(count(op.out))*4});
        std::vector<vk::WriteDescriptorSet> writes;
        for(uint32_t binding=0;binding<4;binding++) writes.push_back(VulkanRuntime::createWriteSet(*sets[i],binding,infos[binding]));
        device.updateDescriptorSets(writes,{});
    }
    auto cmd=instance.cmdBuf();cmd->reset();cmd->begin(vk::CommandBufferBeginInfo{.flags=vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    cmd->copyBuffer(staging.first,kernel.first,vk::BufferCopy{.srcOffset=0,.dstOffset=0,.size=9*4});
    measurement.stagingCopy(9*sizeof(float));
    cmd->copyBuffer(staging.first,zero.first,vk::BufferCopy{.srcOffset=0,.dstOffset=0,.size=4});
    measurement.stagingCopy(sizeof(float));
    if(inputBuffer) {
        cmd->copyBuffer(inputBuffer,scratch0.first,vk::BufferCopy{.srcOffset=inputOffset*4,.dstOffset=0,.size=uint64_t(inputCount)*4});
        measurement.gpuCopy(uint64_t(inputCount)*sizeof(float));
    }
    vk::MemoryBarrier initial{.srcAccessMask=vk::AccessFlagBits::eTransferWrite,.dstAccessMask=vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite|vk::AccessFlagBits::eTransferRead};
    cmd->pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,vk::PipelineStageFlagBits::eComputeShader|vk::PipelineStageFlagBits::eTransfer,{}, {initial},{},{});
    std::vector<std::pair<std::string,FeatureShape>> records{{"input",inputShape}};
    uint64_t offset=0;
    auto copy=[&](int slot,FeatureShape shape) {
        uint64_t bytes=uint64_t(count(shape))*4;
        auto& srcBuf=(slot==0)?scratch0.first:scratch1.first;
        cmd->copyBuffer(srcBuf,output.first,vk::BufferCopy{.srcOffset=0,.dstOffset=offset,.size=bytes});
        measurement.gpuCopy(bytes);
        offset+=bytes;
        vk::MemoryBarrier readDone{.srcAccessMask=vk::AccessFlagBits::eTransferRead,.dstAccessMask=vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite};
        cmd->pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,vk::PipelineStageFlagBits::eComputeShader,{}, {readDone},{},{});
    };
    copy(0,inputShape);
    for(size_t i=0;i<ops.size();i++) {
        const auto& op=ops[i];uint32_t n=count(op.out),groups=(n+63)/64;
        const auto grid=dispatchGrid(groups,{limits.maxComputeWorkGroupCount[0],limits.maxComputeWorkGroupCount[1],limits.maxComputeWorkGroupCount[2]});
        cmd->bindPipeline(vk::PipelineBindPoint::eCompute,*pipelines.at(op.shader));
        cmd->bindDescriptorSets(vk::PipelineBindPoint::eCompute,*layout,0,{*sets[i]},{});
        cmd->pushConstants<Push>(*layout,vk::ShaderStageFlagBits::eCompute,0,Push{op.in.batch,op.in.channels,op.out.channels,op.in.height,op.in.width,n});
        cmd->dispatch(grid[0],grid[1],grid[2]);
        measurement.dispatch(DispatchCategory::Feature);
        vk::MemoryBarrier ready{.srcAccessMask=vk::AccessFlagBits::eShaderWrite,.dstAccessMask=vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite|vk::AccessFlagBits::eTransferRead};
        cmd->pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,vk::PipelineStageFlagBits::eComputeShader|vk::PipelineStageFlagBits::eTransfer,{}, {ready},{},{});
        if(capture[i]) {copy((i+1)%2,op.out);records.push_back({op.name,op.out});}
    }
    cmd->end();vk::CommandBuffer rawCmd=*cmd;vk::raii::Fence fence(device,vk::FenceCreateInfo{});
    instance.queue()->submit(vk::SubmitInfo{.commandBufferCount=1,.pCommandBuffers=&rawCmd},fence);instance.waitForFence(fence);
    measurement.completeAfterFence();
    FeatureResultGpu result{std::move(output.first),std::move(output.second),uint32_t(measurement.events.gpuFeatureDispatches),uint64_t(totalOutput)*4,{}};
    uint64_t position=0;
    for(const auto& [name,shape]:records) {
        uint32_t n=count(shape);
        result.tensors.push_back({name,shape,uint32_t(position),n});
        position+=n;
    }
    return result;
}
}
FeatureExtractor::FeatureExtractor(Bin::VulkanInstance& instance,std::filesystem::path shaders):instance_(instance),shaders_(std::move(shaders)) {}
FeatureResultGpu FeatureExtractor::extract(vk::Buffer inputBuffer,uint64_t inputOffset,
                             FeatureShape shape,
                             vk::Buffer weightsBuffer,
                             std::span<const FeatureLayer> layers,bool traceAll) {
    if(shape.channels!=3 || layers.size()!=16) throw std::runtime_error("Invalid VGG19 input/model");
    const auto original=shape;
    const std::array<uint32_t,16> indices{0,2,5,7,10,12,14,16,19,21,23,25,28,30,32,34};
    const std::array<uint32_t,16> channels{64,64,128,128,256,256,256,256,512,512,512,512,512,512,512,512};
    std::vector<Op> ops;
    for(size_t i=0;i<layers.size();i++) {
        const auto& layer=layers[i];
        if(layer.index!=indices[i] || layer.outputChannels!=channels[i]) throw std::runtime_error("Wrong VGG19 layer order/channels");
        if(layer.index==5 || layer.index==10 || layer.index==19 || layer.index==28) addPool(ops,shape,"pool"+std::to_string(layer.index-1));
        if(layer.inputChannels!=shape.channels) throw std::runtime_error("VGG19 channel chain mismatch");
        auto out=shape;out.channels=layer.outputChannels;count(out);
        ops.push_back({"conv"+std::to_string(layer.index),"convolution",shape,out,layer.weightOffset,layer.biasOffset});
        ops.push_back({"relu"+std::to_string(layer.index+1),"relu",out,out});shape=out;
    }
    return run(instance_,shaders_,original,inputBuffer,inputOffset,weightsBuffer,ops,traceAll);
}
FeatureResultGpu FeatureExtractor::unary(vk::Buffer inputBuffer,uint64_t inputOffset,
                           FeatureShape shape,bool pooling) {
    auto original=shape;std::vector<Op> ops;
    if(pooling) addPool(ops,shape,"pool");else ops.push_back({"relu","relu",shape,shape});
    return run(instance_,shaders_,original,inputBuffer,inputOffset,vk::Buffer{},ops,true);
}
}
