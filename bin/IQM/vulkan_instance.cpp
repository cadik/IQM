/*
 * Image Quality Metrics
 * Petr Volf - 2025
 */

#include "vulkan_instance.h"
#include <optional>
#include <string>
#include <iostream>

IQM::Bin::VulkanInstance::VulkanInstance(bool enableValidation,
    const std::string& preferredDevice, bool requireFloat64) {
    this->context = vk::raii::Context{};

    vk::ApplicationInfo appInfo{
        .pApplicationName = "Image Quality Metrics",
        .applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0),
        .pEngineName = "No Engine",
        .engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0),
        .apiVersion = VK_API_VERSION_1_2,
    };

    auto layers = enableValidation
        ? getLayers()
        : std::vector<const char*>{};

    std::vector<const char*> extensions = {
        VK_EXT_DEBUG_UTILS_EXTENSION_NAME,
    };

    bool enableSyncValidation = false;
    if (enableValidation) {
        const char* env = std::getenv("IQM_VULKAN_SYNC_VALIDATION");
        enableSyncValidation = env && std::string(env) == "1";
        if (enableSyncValidation) {
            uint32_t ec = 0;
            vkEnumerateInstanceExtensionProperties(LAYER_VALIDATION.c_str(), &ec, nullptr);
            std::vector<VkExtensionProperties> exts(ec);
            vkEnumerateInstanceExtensionProperties(LAYER_VALIDATION.c_str(), &ec, exts.data());
            bool hasValFeatures = false;
            for (const auto& e : exts) if (std::string(e.extensionName) == VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME) hasValFeatures = true;
            if (!hasValFeatures) {
                uint32_t gec = 0;
                vkEnumerateInstanceExtensionProperties(nullptr, &gec, nullptr);
                std::vector<VkExtensionProperties> gexts(gec);
                vkEnumerateInstanceExtensionProperties(nullptr, &gec, gexts.data());
                for (const auto& e : gexts) if (std::string(e.extensionName) == VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME) hasValFeatures = true;
            }
            if (hasValFeatures) {
                extensions.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
            } else {
                std::cerr << "WARNING: IQM_VULKAN_SYNC_VALIDATION=1 requested but VK_EXT_validation_features not available; sync validation not enabled." << std::endl;
                enableSyncValidation = false;
            }
        }
    }

    vk::ValidationFeatureEnableEXT syncEnable = vk::ValidationFeatureEnableEXT::eSynchronizationValidation;
    vk::ValidationFeaturesEXT validationFeatures{
        .enabledValidationFeatureCount = 1,
        .pEnabledValidationFeatures = &syncEnable,
    };

    vk::InstanceCreateInfo instanceCreateInfo{
        .pNext = enableSyncValidation ? &validationFeatures : nullptr,
        .pApplicationInfo = &appInfo,
        .enabledLayerCount = static_cast<uint32_t>(layers.size()),
        .ppEnabledLayerNames = layers.data(),
        .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
        .ppEnabledExtensionNames = extensions.data()
    };

    this->instance = vk::raii::Instance{this->context, instanceCreateInfo};

    std::cout << "Vulkan validation requested: "
              << (enableValidation ? "ON" : "OFF")
              << std::endl;
    std::cout << "Vulkan explicitly enabled validation layers: "
              << layers.size() << std::endl;

    this->syncValidationEnabled = enableSyncValidation;
    this->initDebugMessenger(enableValidation);
    if (this->syncValidationEnabled) {
        std::cout << "Vulkan synchronization validation enabled (VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT)." << std::endl;
    }
    this->initQueues(preferredDevice, requireFloat64);
}

void IQM::Bin::VulkanInstance::waitForFence(const vk::raii::Fence &fence) const {
    auto res = _device.waitForFences({fence}, true, std::numeric_limits<uint64_t>::max());
    if (res != vk::Result::eSuccess) {
        throw std::runtime_error("Failed to wait for fence");
    }
}

void IQM::Bin::VulkanInstance::initQueues(const std::string& preferredDevice, bool requireFloat64) {
    std::optional<vk::raii::PhysicalDevice> physicalDevice;
    // try to access faster dedicated transfer queue
    int computeQueueIndex = -1;
    int transferQueueIndex = -1;

    auto devices = this->instance.enumeratePhysicalDevices();
    for (const auto& device : devices) {
        auto properties = device.getProperties();

        const std::string name(properties.deviceName.data());
        if (!preferredDevice.empty() && name.find(preferredDevice) == std::string::npos)
            continue;
        if (requireFloat64 && !device.getFeatures().shaderFloat64)
            continue;
        computeQueueIndex = -1;
        transferQueueIndex = -1;

        auto queueFamilyProperties = device.getQueueFamilyProperties();

        int i = 0;
        for (const auto& queueFamily : queueFamilyProperties) {
            if (!(queueFamily.queueFlags & vk::QueueFlagBits::eCompute) && queueFamily.queueFlags & vk::QueueFlagBits::eTransfer && !(queueFamily.queueFlags & vk::QueueFlagBits::eGraphics)) {
                transferQueueIndex = i;
            }

            if (queueFamily.queueFlags & vk::QueueFlagBits::eCompute && queueFamily.queueFlags & vk::QueueFlagBits::eTransfer && queueFamily.queueFlags & vk::QueueFlagBits::eGraphics) {
                computeQueueIndex = i;
            }

            i++;
        }

        if (computeQueueIndex < 0) continue;
        physicalDevice = device;
        this->selectedDevice = name;
        break;
    }

    if (!physicalDevice)
        throw std::runtime_error(requireFloat64
            ? "No matching Vulkan compute device supports shaderFloat64"
            : "No matching Vulkan compute device found");
    this->_physicalDevice = physicalDevice.value();
    this->queueFamilyIndex = computeQueueIndex;
    this->transferQueueFamilyIndex = transferQueueIndex;

    float queuePriority = 1.0f;

    std::vector queues = {
        vk::DeviceQueueCreateInfo{
            .queueFamilyIndex = this->queueFamilyIndex,
            .queueCount = 1,
            .pQueuePriorities = &queuePriority,
        },
        vk::DeviceQueueCreateInfo{
            .queueFamilyIndex = this->transferQueueFamilyIndex,
            .queueCount = 1,
            .pQueuePriorities = &queuePriority,
        }
    };

    // no dedicated transfer queue found
    bool dedicatedTransferQueue = true;
    if (this->transferQueueFamilyIndex == static_cast<unsigned>(-1)) {
        dedicatedTransferQueue = false;
        this->transferQueueFamilyIndex = this->queueFamilyIndex;

        queues = {
            vk::DeviceQueueCreateInfo{
                .queueFamilyIndex = this->queueFamilyIndex,
                .queueCount = 1,
                .pQueuePriorities = &queuePriority,
            },
        };
    }

    std::vector<char*> deviceExtensions = {};

    const vk::PhysicalDeviceFeatures features{.shaderFloat64 = requireFloat64 ? VK_TRUE : VK_FALSE};
    const vk::DeviceCreateInfo deviceCreateInfo{
        .queueCreateInfoCount = static_cast<uint32_t>(queues.size()),
        .pQueueCreateInfos = queues.data(),
        .enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size()),
        .ppEnabledExtensionNames = deviceExtensions.data(),
        .pEnabledFeatures = requireFloat64 ? &features : nullptr,
    };

    this->_device = vk::raii::Device{this->_physicalDevice, deviceCreateInfo};
    this->float64Enabled = requireFloat64;
    this->_queue = std::make_shared<vk::raii::Queue>(this->_device.getQueue(this->queueFamilyIndex, 0));

    if (dedicatedTransferQueue) {
        this->transferQueue = std::make_shared<vk::raii::Queue>(this->_device.getQueue(this->transferQueueFamilyIndex, 0));
    } else {
        this->transferQueue = this->_queue;
    }

    vk::CommandPoolCreateInfo commandPoolCreateInfo{
        .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        .queueFamilyIndex = static_cast<unsigned>(computeQueueIndex),
    };

    this->commandPool = std::make_shared<vk::raii::CommandPool>(vk::raii::CommandPool{this->_device, commandPoolCreateInfo});

    vk::CommandBufferAllocateInfo commandBufferAllocateInfo{
        .commandPool = *this->commandPool,
        .commandBufferCount = 2,
    };

    auto bufs = vk::raii::CommandBuffers{this->_device, commandBufferAllocateInfo};
    this->cmd_buffer = std::make_shared<vk::raii::CommandBuffer>(std::move(bufs[0]));
    this->cmd_bufferTransfer = std::make_shared<vk::raii::CommandBuffer>(std::move(bufs[1]));

    if (dedicatedTransferQueue) {
        vk::CommandPoolCreateInfo commandPoolCreateInfoTransfer {
            .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
            .queueFamilyIndex = static_cast<unsigned>(transferQueueIndex),
        };

        this->commandPoolTransfer = std::make_shared<vk::raii::CommandPool>(vk::raii::CommandPool{this->_device, commandPoolCreateInfoTransfer});

        commandBufferAllocateInfo = {
            .commandPool = *this->commandPoolTransfer,
            .commandBufferCount = 1,
        };

        this->cmd_bufferTransfer = std::make_shared<vk::raii::CommandBuffer>(std::move(vk::raii::CommandBuffers{this->_device, commandBufferAllocateInfo}.front()));
    }
}

std::vector<const char *> IQM::Bin::VulkanInstance::getLayers() {
    uint32_t layerCount;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);

    std::vector<VkLayerProperties> availableLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());

    for (const auto &layer : availableLayers) {
        if (strcmp(layer.layerName,  LAYER_VALIDATION.c_str()) == 0) {
            std::vector layers = {LAYER_VALIDATION.c_str()};
            return layers;
        }
    }

    return {};
}

void IQM::Bin::VulkanInstance::initDebugMessenger(bool enableValidation) {
    if (!enableValidation) {
        return;
    }

    // Verify validation layer is actually enabled
    bool layerEnabled = false;
    for (const char* layerName : getLayers()) {
        if (strcmp(layerName, LAYER_VALIDATION.c_str()) == 0) {
            layerEnabled = true;
            break;
        }
    }

    if (!layerEnabled) {
        std::cerr << "WARNING: Validation layer requested but VK_LAYER_KHRONOS_validation not available!" << std::endl;
        return;
    }

    // Create debug messenger callback
    auto debugCallback = [](vk::DebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
                            vk::DebugUtilsMessageTypeFlagsEXT messageType,
                            const vk::DebugUtilsMessengerCallbackDataEXT* pCallbackData,
                            void* pUserData) -> vk::Bool32 {
        auto* inst = static_cast<VulkanInstance*>(pUserData);
        std::string severityStr;
        if (messageSeverity & vk::DebugUtilsMessageSeverityFlagBitsEXT::eVerbose) severityStr = "VERBOSE";
        else if (messageSeverity & vk::DebugUtilsMessageSeverityFlagBitsEXT::eInfo) severityStr = "INFO";
        else if (messageSeverity & vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning) {
            severityStr = "WARNING";
            if (inst) ++inst->validationWarnings;
        } else if (messageSeverity & vk::DebugUtilsMessageSeverityFlagBitsEXT::eError) {
            severityStr = "ERROR";
            if (inst) ++inst->validationErrors;
        } else severityStr = "UNKNOWN";

        std::string typeStr;
        if (messageType & vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral) typeStr = "GENERAL";
        else if (messageType & vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation) typeStr = "VALIDATION";
        else if (messageType & vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance) typeStr = "PERFORMANCE";
        else if (messageType & vk::DebugUtilsMessageTypeFlagBitsEXT::eDeviceAddressBinding) typeStr = "DEVICE_ADDRESS_BINDING";
        else typeStr = "UNKNOWN";

        std::cerr << "[" << severityStr << "][" << typeStr << "] " << pCallbackData->pMessage << std::endl;
        return VK_FALSE;
    };

    vk::DebugUtilsMessengerCreateInfoEXT createInfo{
        .messageSeverity = vk::DebugUtilsMessageSeverityFlagBitsEXT::eVerbose | vk::DebugUtilsMessageSeverityFlagBitsEXT::eInfo | vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning | vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
        .messageType = vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral | vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation | vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance | vk::DebugUtilsMessageTypeFlagBitsEXT::eDeviceAddressBinding,
        .pfnUserCallback = debugCallback,
        .pUserData = this,
    };

    this->debugMessenger = this->instance.createDebugUtilsMessengerEXT(createInfo);
    std::cout << "Vulkan validation layers enabled with debug messenger." << std::endl;
}
