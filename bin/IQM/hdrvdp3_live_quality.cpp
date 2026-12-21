#include "hdrvdp3_live_quality.h"
#include "../shared/hdrvdp3_single_cli.h"
#include <filesystem>
#include <sstream>
#include <iomanip>
#include <vector>
#include <stdexcept>
#include <iostream>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
namespace IQM::Bin {

namespace {

class ScopedResidentEnvironment {
    struct Entry {
        std::string name;
        std::optional<std::string> previous;
    };

    std::vector<Entry> saved;

    static int write(
        const char* name,
        const char* value
    ) noexcept {
#ifdef _WIN32
        return _putenv_s(name, value ? value : "");
#else
        return value
            ? ::setenv(name, value, 1)
            : ::unsetenv(name);
#endif
    }

    void restore() noexcept {
        for(auto it=saved.rbegin();it!=saved.rend();++it) {
            if(write(
                it->name.c_str(),
                it->previous
                    ? it->previous->c_str()
                    : nullptr
            )!=0) {
                std::cerr
                    <<"Failed to restore HDRVDP3 environment: "
                    <<it->name<<'\n';
            }
        }
        saved.clear();
    }

    void apply(
        const char* name,
        const char* value
    ) {
        const char* old=std::getenv(name);

        Entry entry{name,std::nullopt};

        if(old) entry.previous=std::string(old);

        saved.push_back(std::move(entry));

        if(write(name,value)!=0)
            throw std::runtime_error(
                std::string("Cannot configure HDRVDP3 environment: ")
                +name
            );
    }

public:
    explicit ScopedResidentEnvironment(bool active) {
        if(!active) return;

        try {
            // Disable inherited experimental and diagnostic options.
            apply("IQM_HDRVDP3_709",nullptr);
            apply("IQM_HDRVDP3_CIVDM_DIAG",nullptr);
            apply("IQM_HDRVDP3_CIVDM_PIXEL_DIAG",nullptr);
            apply("IQM_HDRVDP3_CSF_4K_PROBE",nullptr);
            apply("IQM_HDRVDP3_CSF_PROBE",nullptr);
            apply("IQM_HDRVDP3_CSF_RESIZE_PROBE",nullptr);
            apply("IQM_HDRVDP3_DEBUG_ARGS",nullptr);
            apply("IQM_HDRVDP3_DIAG_OUT",nullptr);
            apply("IQM_HDRVDP3_DOUBLE96",nullptr);
            apply("IQM_HDRVDP3_GAUSSIAN_DIAG_DIR",nullptr);
            apply("IQM_HDRVDP3_INPUT_RESIZE_VERIFY",nullptr);
            apply("IQM_HDRVDP3_JND_LUT_STAGING",nullptr);
            apply("IQM_HDRVDP3_LINEAR",nullptr);
            apply("IQM_HDRVDP3_MASKING_INPUT_DIAG",nullptr);
            apply("IQM_HDRVDP3_NO_COMPARISON",nullptr);
            apply("IQM_HDRVDP3_OPTICAL_DIAG",nullptr);
            apply("IQM_HDRVDP3_PATHWAY",nullptr);
            apply("IQM_HDRVDP3_PROBABILITY_DIAG",nullptr);
            apply("IQM_HDRVDP3_RESIDENT_JND_DIAG",nullptr);
            apply("IQM_HDRVDP3_RESIDUAL_COMPARE",nullptr);
            apply("IQM_HDRVDP3_RESIDUAL_PROBE",nullptr);
            apply("IQM_HDRVDP3_RGB",nullptr);
            apply("IQM_HDRVDP3_VISIBILITY_DIAG",nullptr);

            // Enable the validated strict resident execution path.
            apply("IQM_HDRVDP3_FULL_GPU_STAGE1","1");
            apply("IQM_HDRVDP3_PQ_FP64","1");
            apply("IQM_HDRVDP3_STRICT_RESIDENT","1");
            apply("IQM_HDRVDP3_RESIDENT_MUTUAL","1");
            apply("IQM_HDRVDP3_RESIDENT_RESIDUAL","1");
            apply("IQM_HDRVDP3_RESIDENT_CSF","1");
            apply("IQM_HDRVDP3_RESIDENT_MASKING","1");
            apply("IQM_HDRVDP3_RESIDENT_COMPARISON","1");
            apply("IQM_HDRVDP3_RESIDENT_POOLING","1");
            apply("IQM_HDRVDP3_RESIDENT_FINAL_SCORE","1");
            apply("IQM_HDRVDP3_RESIDENT_VISIBILITY","1");
            apply("IQM_HDRVDP3_RESIDENT_CIVDM",nullptr);
            apply("IQM_HDRVDP3_RESIDENT_JND","1");

            apply("IQM_HDRVDP3_DIAG_RUN","0");

        } catch(...) {
            restore();
            throw;
        }
    }

    ScopedResidentEnvironment(
        const ScopedResidentEnvironment&
    )=delete;

    ScopedResidentEnvironment& operator=(
        const ScopedResidentEnvironment&
    )=delete;

    ~ScopedResidentEnvironment() noexcept {
        restore();
    }
};

}
int run_hdrvdp3_live_quality_cli(const Args& args){
    const auto& q=*args.hdrvdp3Quality;const std::filesystem::path runtime=q.runtimeDirectory;
    const bool strictFullGpu=q.profile=="live-full-gpu";

    if(strictFullGpu && (q.fftwLibrary || q.cpuSp0))
        throw std::invalid_argument(
            "live-full-gpu forbids FFTW and CPU SP0"
        );

    ScopedResidentEnvironment residentEnvironment(
        strictFullGpu
    );

    if(strictFullGpu) {
        for(const auto* name:{
            "pq_display_fp64.spv",
            "jnd.spv",
            "sp0_corrdn.spv",
            "sp0_base_mean.spv",
            "adaptation_lmsr.spv"
        }) {
            if(!std::filesystem::is_regular_file(runtime/name))
                throw std::invalid_argument(
                    std::string("Missing live-full-gpu runtime shader: ")
                    +name
                );
        }
    }
    for(const auto* name:{"projection.spv","mask.spv","mutual.spv","resize.spv","adaptation.spv","padding.spv"})
        if(!std::filesystem::is_regular_file(runtime/name))throw std::invalid_argument(std::string("Missing live-hybrid runtime shader: ")+name);
    std::ostringstream ppd;ppd<<std::setprecision(17)<<q.pixelsPerDegree;
    std::vector<std::string> values{strictFullGpu ? "IQM live-full-gpu" : "IQM live-hybrid","--input",args.inputPath,"--ref",args.refPath,
        "--task","quality","--encoding","pq-bt2020-rgb16","--ppd",ppd.str(),"--model-data",(runtime/"model").string(),
        "--output",*q.exportDirectory};

    if(q.fftwLibrary){
        values.emplace_back("--fftw");
        values.push_back(*q.fftwLibrary);
    }
    const char* noCmpEnv=getenv("IQM_HDRVDP3_NO_COMPARISON");
    const bool noCmp = (noCmpEnv && std::string(noCmpEnv)=="1");
    for(const auto& pair:{std::pair{"--projection-shader","projection.spv"},std::pair{"--comparison-shader","mask.spv"},
        std::pair{"--mutual-shader","mutual.spv"},std::pair{"--comparison-resize-shader","resize.spv"},
        std::pair{"--adaptation-input-shader","adaptation.spv"},std::pair{"--padding-shader","padding.spv"}}){
        if(noCmp && std::string(pair.first)=="--comparison-shader") continue;
        values.emplace_back(pair.first);values.push_back((runtime/pair.second).string());}
    if(const char* dbg=getenv("IQM_HDRVDP3_DEBUG_ARGS"); dbg && std::string(dbg)=="1"){
        std::cerr<<"[DBG] IQM_HDRVDP3_FULL_GPU_STAGE1="<<(getenv("IQM_HDRVDP3_FULL_GPU_STAGE1")?getenv("IQM_HDRVDP3_FULL_GPU_STAGE1"):"<unset>")<<"\n";
        std::cerr<<"[DBG] IQM_HDRVDP3_NO_COMPARISON="<<(noCmpEnv?noCmpEnv:"<unset>")<<"\n";
        std::cerr<<"[DBG] noCmp="<<(noCmp?"1":"0")<<"\n";
        for(size_t i=0;i<values.size();++i) std::cerr<<"[DBG] argv["<<i<<"]="<<values[i]<<"\n";
        bool hasCmp=false; for(const auto&v:values) if(v=="--comparison-shader") hasCmp=true; std::cerr<<"[DBG] has_comparison_shader="<<(hasCmp?"1":"0")<<"\n";
    }
    if(const char* stage=getenv("IQM_HDRVDP3_FULL_GPU_STAGE1"); stage && std::string(stage)=="1"){
        const char* pqFp64Env = getenv("IQM_HDRVDP3_PQ_FP64");
        const bool pqFp64 = pqFp64Env && std::string(pqFp64Env) == "1";

        const auto pqShader = runtime /
            (pqFp64 ? "pq_display_fp64.spv" : "pq_display.spv");

        if (!std::filesystem::is_regular_file(pqShader))
            throw std::invalid_argument(
                "Missing PQ display shader: " + pqShader.string());

        values.emplace_back("--pq-display-shader");
        values.push_back(pqShader.string());
        if(std::filesystem::is_regular_file(runtime/"jnd.spv")){ values.emplace_back("--jnd-shader"); values.push_back((runtime/"jnd.spv").string()); }
        if(std::filesystem::is_regular_file(runtime/"sp0_corrdn.spv")){ values.emplace_back("--sp0-corrdn-shader"); values.push_back((runtime/"sp0_corrdn.spv").string()); }
        if(std::filesystem::is_regular_file(runtime/"sp0_base_mean.spv")){ values.emplace_back("--sp0-base-mean-shader"); values.push_back((runtime/"sp0_base_mean.spv").string()); }
        for(size_t i=0;i+1<values.size();++i){ if(values[i]=="--adaptation-input-shader" && std::filesystem::is_regular_file(runtime/"adaptation_lmsr.spv")) values[i+1]=(runtime/"adaptation_lmsr.spv").string(); }
        values.emplace_back("--full-gpu");
    }
    if(strictFullGpu && !args.enableValidation)
        values.emplace_back("--disable-validation");
    if(q.cpuSp0) values.emplace_back("--cpu-sp0");
    std::vector<const char*> argv;for(const auto& value:values)argv.push_back(value.c_str());
    return run_hdrvdp3_single_cli(static_cast<int>(argv.size()),argv.data());
}
}
