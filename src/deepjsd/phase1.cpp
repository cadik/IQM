#include <IQM/deepjsd/phase1.h>
#include <IQM/deepjsd/runtime_counters.h>
#include <IQM/deepjsd/dispatch.h>
#include <IQM/base/vulkan_runtime.h>
#include <vulkan_res.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace IQM::DeepJSD {
namespace {
using GPU::VulkanRuntime;
struct Push {
    uint32_t c,h,w,hp,wp; int32_t left;
    uint32_t m,ox,oy,ax,by,p,q,lm,kp,kq,js,l2,weight,combined,mean;
};
static_assert(sizeof(Push)==84);
struct Region { std::string name; uint32_t offset,count; };
uint32_t rounded8(uint32_t n) {
    const uint32_t q=n/8,r=n%8;
    return (q+(r>4 || (r==4 && (q&1))))*8;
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
struct ArenaResult {
    vk::raii::Buffer buffer;
    vk::raii::DeviceMemory memory;
    uint64_t bytes;
    std::vector<float> hostData;
};
ArenaResult executeGpu(Bin::VulkanInstance& instance,const std::filesystem::path& shaders,
                      const Push& push,uint64_t arenaWords,
                      const std::vector<std::pair<std::string,uint32_t>>& stages,
                      vk::Buffer xBuffer,uint64_t xOffset,
                      vk::Buffer yBuffer,uint64_t yOffset,
                      uint64_t inputCount,
                      bool readback,
                      std::array<uint32_t,3> diagnosticLimits={},
                      uint64_t readbackOffsetWords=0,uint64_t readbackWordCount=0,
                      ReadbackCategory readbackCategory=ReadbackCategory::Intermediate) {
    RuntimeBatch measurement;
    const auto& device=*instance.device();
    uint64_t bytes=uint64_t(arenaWords)*4;
    if(!bytes || bytes>std::numeric_limits<unsigned>::max() ||
       bytes>instance.physicalDevice()->getProperties().limits.maxStorageBufferRange)
        throw std::runtime_error("Arena exceeds device buffer limit");
    auto allocation=Bin::VulkanResource::createBuffer(device,*instance.physicalDevice(),unsigned(bytes),
        vk::BufferUsageFlagBits::eStorageBuffer|vk::BufferUsageFlagBits::eTransferDst|vk::BufferUsageFlagBits::eTransferSrc,
        vk::MemoryPropertyFlagBits::eDeviceLocal);
    auto& buffer=allocation.first; auto& memory=allocation.second; buffer.bindMemory(memory,0);
    auto setLayout=VulkanRuntime::createDescLayout(device,{{vk::DescriptorType::eStorageBuffer,1}});
    auto layout=VulkanRuntime::createPipelineLayout(device,{*setLayout},VulkanRuntime::createPushConstantRange(sizeof(Push)));
    auto pool=VulkanRuntime::createDescPool(device,1,{{vk::DescriptorType::eStorageBuffer,1}});
    vk::DescriptorSetLayout raw=*setLayout;
    auto sets=vk::raii::DescriptorSets(device,vk::DescriptorSetAllocateInfo{.descriptorPool=*pool,.descriptorSetCount=1,.pSetLayouts=&raw});
    std::vector<vk::DescriptorBufferInfo> infos{{*buffer,0,bytes}};
    device.updateDescriptorSets({VulkanRuntime::createWriteSet(*sets[0],0,infos)},{});
    std::vector<vk::raii::ShaderModule> modules;
    std::vector<vk::raii::Pipeline> pipelines;
    std::vector<std::array<uint32_t,3>> grids;
    for(const auto& [stage,groups]:stages) {
        const auto limits=instance.physicalDevice()->getProperties().limits.maxComputeWorkGroupCount;
        std::array<uint32_t,3> selected{limits[0],limits[1],limits[2]};
        if(diagnosticLimits!=std::array<uint32_t,3>{}) {
            for(size_t k=0;k<3;k++) {
                if(!diagnosticLimits[k] || diagnosticLimits[k]>selected[k]) throw std::runtime_error("Invalid diagnostic dispatch limit");
                selected[k]=diagnosticLimits[k];
            }
        }
        grids.push_back(dispatchGrid(groups,selected));
        modules.push_back(VulkanRuntime::createShaderModule(device,loadShader(shaders/(stage+".spv"))));
        pipelines.push_back(VulkanRuntime::createComputePipeline(device,modules.back(),layout));
    }
    auto cmd=instance.cmdBuf();cmd->reset();cmd->begin(vk::CommandBufferBeginInfo{.flags=vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    cmd->fillBuffer(*buffer,0,bytes,0u);
    measurement.fill(bytes);
    vk::MemoryBarrier fillBarrier{.srcAccessMask=vk::AccessFlagBits::eTransferWrite,.dstAccessMask=vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite|vk::AccessFlagBits::eTransferRead|vk::AccessFlagBits::eTransferWrite};
    cmd->pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,vk::PipelineStageFlagBits::eComputeShader|vk::PipelineStageFlagBits::eTransfer,{}, {fillBarrier},{},{});
    if(xBuffer && inputCount>0) {
        cmd->copyBuffer(xBuffer,*buffer,vk::BufferCopy{.srcOffset=xOffset*4,.dstOffset=0,.size=inputCount*4});
        measurement.gpuCopy(inputCount*sizeof(float));
    }
    if(yBuffer && inputCount>0) {
        cmd->copyBuffer(yBuffer,*buffer,vk::BufferCopy{.srcOffset=yOffset*4,.dstOffset=inputCount*4,.size=inputCount*4});
        measurement.gpuCopy(inputCount*sizeof(float));
    }
    if((xBuffer||yBuffer) && inputCount>0) {
        vk::MemoryBarrier copyBarrier{.srcAccessMask=vk::AccessFlagBits::eTransferWrite,.dstAccessMask=vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite};
        cmd->pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,vk::PipelineStageFlagBits::eComputeShader,{}, {copyBarrier},{},{});
    }
    cmd->bindDescriptorSets(vk::PipelineBindPoint::eCompute,*layout,0,{*sets[0]},{});
    cmd->pushConstants<Push>(*layout,vk::ShaderStageFlagBits::eCompute,0,push);
    for(size_t i=0;i<stages.size();i++) {
        cmd->bindPipeline(vk::PipelineBindPoint::eCompute,*pipelines[i]);
        cmd->dispatch(grids[i][0],grids[i][1],grids[i][2]);
        measurement.dispatch(stages[i].first=="aggregate"?DispatchCategory::Aggregation:DispatchCategory::Metric);
        vk::MemoryBarrier barrier{.srcAccessMask=vk::AccessFlagBits::eShaderWrite,
            .dstAccessMask=vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite|vk::AccessFlagBits::eTransferRead};
        cmd->pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,vk::PipelineStageFlagBits::eComputeShader|vk::PipelineStageFlagBits::eTransfer,{}, {barrier},{},{});
    }
    vk::raii::Buffer readbackBuf{nullptr};
    vk::raii::DeviceMemory readbackMem{nullptr};
    uint64_t rbOffset=readbackOffsetWords*4;
    uint64_t rbBytes=(readbackWordCount?readbackWordCount:arenaWords-readbackOffsetWords)*4;
    if(readback) {
        if(readbackOffsetWords>arenaWords || rbBytes==0 || (readbackOffsetWords+rbBytes/4)>arenaWords)
            throw std::runtime_error("Invalid readback range");
        auto rb=Bin::VulkanResource::createBuffer(device,*instance.physicalDevice(),unsigned(rbBytes),
            vk::BufferUsageFlagBits::eTransferDst,
            vk::MemoryPropertyFlagBits::eHostVisible|vk::MemoryPropertyFlagBits::eHostCoherent);
        readbackBuf=std::move(rb.first); readbackMem=std::move(rb.second); readbackBuf.bindMemory(readbackMem,0);
        cmd->copyBuffer(*buffer,*readbackBuf,vk::BufferCopy{.srcOffset=rbOffset,.dstOffset=0,.size=rbBytes});
        measurement.deviceReadbackCopy(rbBytes);
        vk::MemoryBarrier after{.srcAccessMask=vk::AccessFlagBits::eTransferWrite,.dstAccessMask=vk::AccessFlagBits::eHostRead};
        cmd->pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,vk::PipelineStageFlagBits::eHost,{}, {after},{},{});
    }
    cmd->end();vk::CommandBuffer rawCmd=*cmd;vk::raii::Fence fence(device,vk::FenceCreateInfo{});
    instance.queue()->submit(vk::SubmitInfo{.commandBufferCount=1,.pCommandBuffers=&rawCmd},fence);instance.waitForFence(fence);
    ArenaResult result{std::move(buffer),std::move(memory),bytes,{}};
    if(readback) {
        result.hostData.resize(rbBytes/4);
        auto* mapped=static_cast<const float*>(readbackMem.mapMemory(0,rbBytes));
        std::memcpy(result.hostData.data(),mapped,size_t(rbBytes));
        measurement.hostReadback(rbBytes,readbackCategory);
        readbackMem.unmapMemory();
    }
    measurement.completeAfterFence();
    return result;
}
}
Phase1::Phase1(Bin::VulkanInstance& instance,std::filesystem::path shaders):instance_(instance),shaders_(std::move(shaders)) {}
float Phase1::reduceMean(std::span<const float> values) {
    if(values.empty() || values.size()>std::numeric_limits<uint32_t>::max()/4-1)
        throw std::runtime_error("Invalid mean input size");
    for(float value:values) if(!std::isfinite(value)) throw std::runtime_error("Mean inputs must be finite");
    Push pc{};pc.m=uint32_t(values.size());pc.combined=0;pc.mean=pc.m;
    auto arena=Bin::VulkanResource::createBuffer(*instance_.device(),*instance_.physicalDevice(),unsigned((values.size()+1)*4),
        vk::BufferUsageFlagBits::eStorageBuffer|vk::BufferUsageFlagBits::eTransferDst,
        vk::MemoryPropertyFlagBits::eHostVisible|vk::MemoryPropertyFlagBits::eHostCoherent);
    arena.first.bindMemory(arena.second,0);
    auto* mapped=static_cast<float*>(arena.second.mapMemory(0,(values.size()+1)*4));
    std::memcpy(mapped,values.data(),values.size()*4);
    if(activeRuntimeCounters) {++activeRuntimeCounters->intermediateTensorHostReuploadCount;activeRuntimeCounters->intermediateTensorHostReuploadBytes+=values.size_bytes();}
    std::fill_n(mapped+values.size(),1,std::numeric_limits<float>::quiet_NaN());
    arena.second.unmapMemory();
    auto result=executeGpu(instance_,shaders_,pc,uint64_t(values.size())+1,
        {{"mean",1}}, arena.first,0,
                          vk::Buffer{},0, values.size(), true, {}, pc.mean, 1,ReadbackCategory::LayerMean);
    return result.hostData[0];
}
std::vector<float> Phase1::dispatchProbe(uint32_t count,std::array<uint32_t,3> limits) {
    if(!count || count>std::numeric_limits<uint32_t>::max()/4-16) throw std::runtime_error("Invalid dispatch probe size");
    Push pc{};pc.m=count;
    auto result=executeGpu(instance_,shaders_,pc,uint64_t(count)+16,
        {{"dispatch_probe",(count+63)/64}}, vk::Buffer{},0,
                          vk::Buffer{},0, 0, true,limits);
    return result.hostData;
}
LayerResultGpu Phase1::evaluate(Shape shape,
                                vk::Buffer xBuffer,uint32_t xOffset,
                                vk::Buffer yBuffer,uint32_t yOffset) {
    if(!shape.channels || !shape.height || !shape.width || shape.channels>4096 || shape.height>8192 || shape.width>8192)
        throw std::runtime_error("Invalid feature dimensions");
    const uint64_t inputCount=uint64_t(shape.channels)*shape.height*shape.width;
    Push pc{}; pc.c=shape.channels;pc.h=shape.height;pc.w=shape.width;
    pc.hp=rounded8(shape.height);pc.wp=rounded8(shape.width);pc.left=int32_t(pc.wp)-int32_t(pc.w);
    if(!pc.hp || !pc.wp) throw std::runtime_error("Reference rounds dimension to zero; empty metric unsupported");
    uint64_t count=uint64_t(pc.c)*pc.hp*pc.wp;
    if(count>uint64_t(std::numeric_limits<uint32_t>::max())/16 || inputCount>uint64_t(std::numeric_limits<uint32_t>::max()/16)
       || xOffset>std::numeric_limits<uint32_t>::max() || yOffset>std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("Feature indexing overflow");
    pc.m=uint32_t(count/64);
    uint64_t end=0;std::vector<Region> regions;
    auto reserve=[&](const std::string& name,uint64_t n) {
        if(end+n>std::numeric_limits<uint32_t>::max()/4) throw std::runtime_error("Arena indexing overflow");
        uint32_t offset=uint32_t(end);end+=n;
        regions.push_back({name,offset,uint32_t(n)});return offset;
    };
    pc.ox=reserve("input_x",inputCount);pc.oy=reserve("input_y",inputCount);
    pc.ax=reserve("padded_x",count);pc.by=reserve("padded_y",count);
    pc.p=reserve("p",count);pc.q=reserve("q",count);pc.lm=reserve("log_mean",count);
    pc.kp=reserve("kl_p",count);pc.kq=reserve("kl_q",count);
    pc.js=reserve("jsd",pc.m);pc.l2=reserve("l2",pc.m);pc.weight=reserve("weight",pc.m);
    pc.combined=reserve("combined",pc.m);pc.mean=reserve("mean",1);
    if(end*4>instance_.physicalDevice()->getProperties().limits.maxStorageBufferRange)
        throw std::runtime_error("Arena exceeds device storage buffer limit");
    auto result=executeGpu(instance_,shaders_,pc,end,
        {{"pad",uint32_t((count+63)/64)},
         {"softmax",(pc.m+63)/64},
         {"kl_terms",uint32_t((count+63)/64)},
         {"distance",(pc.m+63)/64},
         {"mean",1}},
        xBuffer,uint64_t(xOffset),
        yBuffer,uint64_t(yOffset), inputCount,
        false);
    LayerResultGpu resultGpu{{shape.channels,pc.hp,pc.wp},
        std::move(result.buffer),std::move(result.memory),result.bytes,{}};
    for(const auto& r:regions) if(r.name!="input_x" && r.name!="input_y")
        resultGpu.tensors.push_back({r.name,r.offset,r.count});
    return resultGpu;
}
std::array<float,2> Phase1::aggregate(vk::Buffer meansBuffer,uint32_t meansOffset,uint32_t count) {
    if(count!=6) throw std::runtime_error("DeepJSD aggregation requires six feature means");
    Push pc{};pc.m=6;pc.ox=0;pc.mean=6;
    auto result=executeGpu(instance_,shaders_,pc,8,
        {{"aggregate",1}},
        meansBuffer,uint64_t(meansOffset),
        vk::Buffer{},0, 6, true, {}, pc.mean, 2,ReadbackCategory::FinalScore);
    return {result.hostData[0],result.hostData[1]};
}
std::vector<float> Phase1::numericProbe(std::span<const float> packed,uint32_t columns) {
    if(!columns || columns>4096 || packed.size()!=size_t(7)*64*columns)
        throw std::runtime_error("Invalid numeric probe shape");
    Push pc{};pc.m=columns;pc.kp=uint32_t(packed.size());
    auto arena=Bin::VulkanResource::createBuffer(*instance_.device(),*instance_.physicalDevice(),unsigned(packed.size()*4),
        vk::BufferUsageFlagBits::eStorageBuffer|vk::BufferUsageFlagBits::eTransferDst,
        vk::MemoryPropertyFlagBits::eHostVisible|vk::MemoryPropertyFlagBits::eHostCoherent);
    arena.first.bindMemory(arena.second,0);
    auto* mapped=static_cast<float*>(arena.second.mapMemory(0,packed.size()*4));
    std::memcpy(mapped,packed.data(),packed.size()*4);
    if(activeRuntimeCounters) {++activeRuntimeCounters->intermediateTensorHostReuploadCount;activeRuntimeCounters->intermediateTensorHostReuploadBytes+=packed.size_bytes();}
    arena.second.unmapMemory();
    const uint64_t outCount=uint64_t(24)*64*columns+8*columns-uint64_t(pc.kp);
    auto result=executeGpu(instance_,shaders_,pc,uint64_t(24)*64*columns+8*columns,
        {{"numeric_probe",(columns+63)/64}}, arena.first,0,
                          vk::Buffer{},0, packed.size(), true, {}, pc.kp, outCount);
    return result.hostData;
}
}
