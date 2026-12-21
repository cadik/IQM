#include <IQM/hdrvdp3/gaussian_fft_gpu.h>
#include <vkFFT.h>
#include <stdexcept>
#include <string>

namespace IQM::HDRVDP3 {

namespace {

void fftBarrier(vk::CommandBuffer cmd)
{
    vk::MemoryBarrier barrier{
        .srcAccessMask =
            vk::AccessFlagBits::eMemoryWrite,
        .dstAccessMask =
            vk::AccessFlagBits::eMemoryRead |
            vk::AccessFlagBits::eMemoryWrite
    };

    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eAllCommands,
        vk::PipelineStageFlagBits::eAllCommands,
        {}, {barrier}, {}, {});
}

}

struct ResidentGaussianFFT64::Impl {

    VkDevice device;
    VkPhysicalDevice physical;
    VkQueue queue;
    VkCommandPool pool;

    vk::raii::Fence fence;
    VkFence rawFence;

    VkBuffer spectrum;
    uint64_t bytes;

    VkFFTApplication app{};
    bool initialized=false;

    Impl(
        const vk::raii::Device& d,
        const vk::raii::PhysicalDevice& p,
        vk::Queue q,
        vk::CommandPool cp,
        vk::Buffer buffer,
        uint64_t bufferBytes,
        unsigned width,
        unsigned height, unsigned paddingMultiplier)
        :
        device(static_cast<VkDevice>(*d)),
        physical(static_cast<VkPhysicalDevice>(*p)),
        queue(static_cast<VkQueue>(q)),
        pool(static_cast<VkCommandPool>(cp)),
        fence(d,vk::FenceCreateInfo{}),
        rawFence(static_cast<VkFence>(*fence)),
        spectrum(static_cast<VkBuffer>(buffer)),
        bytes(bufferBytes)
    {
        if(!width || !height ||
           (paddingMultiplier!=1u && paddingMultiplier!=2u) ||
           width>3840u || height>2160u ||
           !q || !cp || !buffer)
            throw std::invalid_argument(
                "Invalid Gaussian FFT configuration");

        if(!p.getFeatures().shaderFloat64)
            throw std::runtime_error(
                "Gaussian FFT requires shaderFloat64");

        const uint64_t expected =
            uint64_t(width)*paddingMultiplier*
            uint64_t(height)*paddingMultiplier*16u;

        if(bytes!=expected)
            throw std::invalid_argument(
                "Gaussian FFT spectrum size mismatch");

        const auto limits=p.getProperties().limits;

        if(bytes>limits.maxStorageBufferRange)
            throw std::runtime_error(
                "Gaussian FFT exceeds maxStorageBufferRange");

        VkFFTConfiguration cfg{};

        cfg.FFTdim=2;
        cfg.size[0]=uint64_t(height)*paddingMultiplier;
        cfg.size[1]=uint64_t(width)*paddingMultiplier;

        cfg.numberBatches=1;
        cfg.bufferNum=1;

        cfg.buffer=&spectrum;
        cfg.bufferSize=&bytes;

        cfg.device=&device;
        cfg.physicalDevice=&physical;
        cfg.queue=&queue;
        cfg.commandPool=&pool;
        cfg.fence=&rawFence;

        cfg.performR2C=0;
        cfg.doublePrecision=1;
        cfg.makeForwardPlanOnly=0;
        cfg.normalize=1;
        cfg.isCompilerInitialized=0;

        const auto status=initializeVkFFT(&app,cfg);

        if(status!=VKFFT_SUCCESS)
            throw std::runtime_error(
                "Gaussian VkFFT initialization failed: "+
                std::to_string(int(status)));

        initialized=true;
    }

    ~Impl()
    {
        if(initialized)
            deleteVkFFT(&app);
    }

    void record(vk::CommandBuffer cmd,int direction)
    {
        if(!cmd || !initialized)
            throw std::invalid_argument(
                "Invalid Gaussian FFT recording");

        fftBarrier(cmd);

        VkCommandBuffer raw=
            static_cast<VkCommandBuffer>(cmd);

        VkFFTLaunchParams launch{};
        launch.commandBuffer=&raw;
        launch.buffer=&spectrum;

        const auto status=
            VkFFTAppend(&app,direction,&launch);

        if(status!=VKFFT_SUCCESS)
            throw std::runtime_error(
                "Gaussian VkFFT append failed: "+
                std::to_string(int(status)));

        fftBarrier(cmd);
    }
};

ResidentGaussianFFT64::ResidentGaussianFFT64(
    const vk::raii::Device& d,
    const vk::raii::PhysicalDevice& p,
    vk::Queue q,
    vk::CommandPool cp,
    vk::Buffer spectrum,
    uint64_t spectrumBytes,
    unsigned width,
    unsigned height, unsigned paddingMultiplier)
    :
    impl_(std::make_unique<Impl>(
        d,p,q,cp,spectrum,spectrumBytes,width,height,paddingMultiplier))
{
}

ResidentGaussianFFT64::~ResidentGaussianFFT64()=default;

void ResidentGaussianFFT64::recordForward(
    vk::CommandBuffer cmd)
{
    impl_->record(cmd,-1);
}

void ResidentGaussianFFT64::recordInverse(
    vk::CommandBuffer cmd)
{
    impl_->record(cmd,1);
}

}