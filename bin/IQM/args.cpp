/*
 * Image Quality Metrics
 * Petr Volf - 2025
 */

#include "args.h"
#include <cstring>
#include <stdexcept>
#include <cmath>
#include <unordered_set>

IQM::Bin::Args::Args(const unsigned argc, const char *argv[]) {
    bool parsedMethod = false;
    bool parsedInput = false;
    bool parsedReference = false;
    std::unordered_set<std::string> hdrOptions;

    unsigned i = 1;
    while (i < argc)  {
        const std::string key(argv[i]);
        if(key.rfind("--hdrvdp3-",0)==0) {
            if(key!="--hdrvdp3-profile"&&key!="--hdrvdp3-fftw"&&key!="--hdrvdp3-runtime"&&key!="--hdrvdp3-spectral-data"&&key!="--hdrvdp3-export"&&key!="--hdrvdp3-ppd"&&key!="--hdrvdp3-age"&&key!="--hdrvdp3-encoding"&&key!="--hdrvdp3-display"&&key!="--hdrvdp3-device"&&key!="--hdrvdp3-cpu-sp0")
                throw std::runtime_error("Unknown HDRVDP3 option: "+key);
            if(key=="--hdrvdp3-cpu-sp0"){
                if(!hdrOptions.insert(key).second)throw std::runtime_error("Duplicate option: "+key);
                if(!hdrvdp3Quality)hdrvdp3Quality.emplace();
                hdrvdp3Quality->cpuSp0=true;
                i+=1;continue;
            }
            if(!hdrOptions.insert(key).second)throw std::runtime_error("Duplicate option: "+key);
            if(i+1>=argc||!argv[i+1][0]||std::string(argv[i+1]).rfind("--",0)==0)
                throw std::runtime_error("Missing value for "+key);
            if(!hdrvdp3Quality)hdrvdp3Quality.emplace();
            const std::string value(argv[i+1]);
            if(key=="--hdrvdp3-profile")hdrvdp3Quality->profile=value;
            else if(key=="--hdrvdp3-fftw")hdrvdp3Quality->fftwLibrary=value;
            else if(key=="--hdrvdp3-runtime")hdrvdp3Quality->runtimeDirectory=value;
            else if(key=="--hdrvdp3-spectral-data")hdrvdp3Quality->spectralDirectory=value;
            else if(key=="--hdrvdp3-export")hdrvdp3Quality->exportDirectory=value;
            else if(key=="--hdrvdp3-encoding")hdrvdp3Quality->encoding=value;
            else if(key=="--hdrvdp3-device")hdrvdp3Quality->device=value;
            else if(key=="--hdrvdp3-display")hdrvdp3Quality->rgbDisplay=value;
            else {
                double number;size_t consumed=0;
                try{number=std::stod(value,&consumed);}catch(const std::exception&){throw std::runtime_error("Invalid number for "+key);}
                if(consumed!=value.size()||!std::isfinite(number))throw std::runtime_error("Invalid number for "+key);
                if(key=="--hdrvdp3-ppd")hdrvdp3Quality->pixelsPerDegree=number;
                else hdrvdp3Quality->observerAge=number;
            }
            i+=2;continue;
        }
        if (strcmp(argv[i], "--method") == 0) {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing method argument");
            }
            if (strcmp(argv[i + 1], "SSIM") == 0) {
                this->method = Method::SSIM;
            } else if (strcmp(argv[i + 1], "CW_SSIM_CPU") == 0) {
                this->method = Method::CW_SSIM_CPU;
            } else if (strcmp(argv[i + 1], "SVD") == 0) {
                this->method = Method::SVD;
            } else if (strcmp(argv[i + 1], "FSIM") == 0) {
                this->method = Method::FSIM;
            } else if (strcmp(argv[i + 1], "FLIP") == 0) {
                this->method = Method::FLIP;
            } else if (strcmp(argv[i + 1], "PSNR") == 0) {
                this->method = Method::PSNR;
            } else if (strcmp(argv[i + 1], "LPIPS") == 0) {
                this->method = Method::LPIPS;
            } else if (strcmp(argv[i + 1], "HDRVDP3") == 0) {
                this->method = Method::HDRVDP3;
            } else if (strcmp(argv[i + 1], "LOCAL_ADAPT") == 0) {
                this->method = Method::LOCAL_ADAPT;
            } else {
                throw std::runtime_error("Unknown method");
            }
            parsedMethod = true;
            i+=2;
            continue;
        }

        if (strcmp(argv[i], "--input") == 0) {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing input argument");
            }

            this->inputPath = std::string(argv[i + 1]);
            parsedInput = true;
            i+=2;
            continue;
        }

        if (strcmp(argv[i], "--ref") == 0) {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing reference argument");
            }

            this->refPath = std::string(argv[i + 1]);
            parsedReference = true;
            i+=2;
            continue;
        }

        if (strcmp(argv[i], "--output") == 0) {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing output argument");
            }

            this->outputPath = std::string(argv[i + 1]);
            i+=2;
            continue;
        }

        if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            this->verbose = true;
            i += 1;
            continue;
        }
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            this->printHelp = true;
            return;
        }
        if (strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--colorize") == 0) {
            this->colorize = true;
            i += 1;
            continue;
        }
        if (strcmp(argv[i], "--enable-validation") == 0) {
            this->enableValidation = true;
            i += 1;
            continue;
        }

        if (i + 1 >= argc) {
            throw std::runtime_error("Missing value argument");
        }
        this->options.emplace(std::string(argv[i]), std::string(argv[i + 1]));
        i+=2;
    }

    if (!parsedMethod) {
        throw std::runtime_error("missing method");
    }
    if(hdrvdp3Quality&&method!=Method::HDRVDP3)throw std::runtime_error("HDRVDP3 options require --method HDRVDP3");
    if(method==Method::HDRVDP3&&(parsedInput||parsedReference||hdrvdp3Quality)) {
        if(!parsedInput||!parsedReference||inputPath.empty()||refPath.empty())throw std::runtime_error("HDRVDP3 luminance input requires both --input and --ref PFM files");
        if(!hdrvdp3Quality||hdrvdp3Quality->runtimeDirectory.empty())throw std::runtime_error("HDRVDP3 luminance input requires --hdrvdp3-runtime");
        if(outputPath)throw std::runtime_error("HDRVDP3 quality uses --hdrvdp3-export, not --output");
        const auto& quality=*hdrvdp3Quality;
        if(quality.profile=="live-full-gpu") {
            if(quality.encoding!="pq-bt2020-rgb16")
                throw std::runtime_error("live-full-gpu requires explicit --hdrvdp3-encoding pq-bt2020-rgb16");

            if(!quality.exportDirectory||quality.exportDirectory->empty()||!hdrOptions.contains("--hdrvdp3-ppd"))
                throw std::runtime_error("live-full-gpu requires --hdrvdp3-export and explicit --hdrvdp3-ppd");

            if(quality.pixelsPerDegree!=62.729130063099447)
                throw std::runtime_error("live-full-gpu requires validated PPD 62.729130063099447");

            if(quality.observerAge!=24||quality.spectralDirectory||quality.device||(quality.rgbDisplay&&*quality.rgbDisplay!="oled"))
                throw std::runtime_error("live-full-gpu fixes age24/OLED and model data from its runtime; no spectral/device override");

            if(quality.fftwLibrary)
                throw std::runtime_error("live-full-gpu forbids --hdrvdp3-fftw");

            if(quality.cpuSp0)
                throw std::runtime_error("live-full-gpu forbids --hdrvdp3-cpu-sp0");

            if(colorize)
                throw std::runtime_error("live-full-gpu produces numerical outputs, not a colorized image");

            if(!options.empty())
                throw std::runtime_error("Unsupported option for live-full-gpu");

            return;
        }
        if(quality.profile=="live-hybrid") {
            if(quality.encoding!="pq-bt2020-rgb16")throw std::runtime_error("live-hybrid requires explicit --hdrvdp3-encoding pq-bt2020-rgb16");
            if(!quality.exportDirectory||!hdrOptions.contains("--hdrvdp3-ppd"))throw std::runtime_error("live-hybrid requires --hdrvdp3-export and explicit --hdrvdp3-ppd");
            if(quality.pixelsPerDegree<26||quality.pixelsPerDegree>256)throw std::runtime_error("live-hybrid PPD must be in [26,256]");
            if(quality.observerAge!=24||quality.spectralDirectory||quality.device||(quality.rgbDisplay&&*quality.rgbDisplay!="oled"))throw std::runtime_error("live-hybrid fixes age24/OLED and model data from its runtime; no spectral/device override");
            if(colorize)throw std::runtime_error("live-hybrid produces numerical quality outputs, not a colorized image");
            if(!options.empty())throw std::runtime_error("Unsupported option for live-hybrid");
            return;
        }
        if(quality.cpuSp0)throw std::runtime_error("--hdrvdp3-cpu-sp0 requires --hdrvdp3-profile live-hybrid");
        if(quality.profile!="legacy"||quality.fftwLibrary)throw std::runtime_error("Unsupported HDRVDP3 profile or FFTW option for legacy profile");
        if(quality.encoding!="luminance"&&quality.encoding!="rgb-native"&&quality.encoding!="rgb-bt.709"&&quality.encoding!="rgb-bt.2020"&&quality.encoding!="xyz"&&quality.encoding!="srgb-display")throw std::runtime_error("Unsupported HDRVDP3 encoding");
        if(quality.device&&quality.encoding!="srgb-display")throw std::runtime_error("Device override requires srgb-display encoding");
        if(quality.encoding=="srgb-display"&&quality.spectralDirectory)throw std::runtime_error("sRGB model data must come from the Double96 runtime"  );
        if(quality.encoding!="luminance"){
            if(!quality.rgbDisplay||(*quality.rgbDisplay!="led-lcd-srgb"&&*quality.rgbDisplay!="led-lcd-wcg"&&*quality.rgbDisplay!="oled"))throw std::runtime_error("RGB requires --hdrvdp3-display led-lcd-srgb|led-lcd-wcg|oled");
            if(quality.encoding!="srgb-display"&&!quality.spectralDirectory)throw std::runtime_error("RGB requires --hdrvdp3-spectral-data");
            if(quality.pixelsPerDegree!=30||quality.observerAge!=24)throw std::runtime_error("RGB supports30ppd/age24 only");
        }else if(quality.rgbDisplay)throw std::runtime_error("Display option requires rgb-native encoding");
        if(quality.pixelsPerDegree!=30&&quality.pixelsPerDegree!=60)throw std::runtime_error("Unvalidated HDRVDP3 pixels per degree");
        if(quality.observerAge!=24&&quality.observerAge!=60&&quality.observerAge!=60.001)throw std::runtime_error("Unvalidated HDRVDP3 observer age");
        if(quality.observerAge!=24&&!quality.spectralDirectory)throw std::runtime_error("Nondefault HDRVDP3 age requires --hdrvdp3-spectral-data");
    }
    // LOCAL_ADAPT and HDRVDP3 use built-in test input and reference, so input/ref are optional
    if (this->method != Method::LOCAL_ADAPT && this->method != Method::HDRVDP3) {
        if (!parsedInput) {
            throw std::runtime_error("missing input");
        }
        if (!parsedReference) {
            throw std::runtime_error("missing reference");
        }
    }
}

