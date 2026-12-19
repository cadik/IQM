#include "deepjsd.h"
#include <IQM/deepjsd/evaluator.h>
#include "../../IQM/vulkan_instance.h"
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <set>
#include <fstream>

namespace IQM::Bin {
int deepjsd_run(const Args& args,const std::vector<Match>& matches) {
    const std::set<std::string> supported{"--deepjsd-model","--deepjsd-shaders","--deepjsd-device","--deepjsd-repeat","--deepjsd-diagnostics","--deepjsd-preprocess-only"};
    for(const auto& [key,value]:args.options)
        if(!supported.contains(key)) throw std::runtime_error("Unsupported DeepJSD option: "+key);
    if(args.colorize || args.outputPath) throw std::runtime_error("DeepJSD produces a scalar on stdout; --output and --colorize are unsupported");
    auto required=[&](const char* key)->const std::string& {
        auto it=args.options.find(key);
        if(it==args.options.end() || it->second.empty()) throw std::runtime_error(std::string("DeepJSD requires ")+key);
        return it->second;
    };
    const auto& model=required("--deepjsd-model");const auto& shaders=required("--deepjsd-shaders");
    unsigned repeats=1;
    if(auto it=args.options.find("--deepjsd-repeat");it!=args.options.end()) {
        const auto& s=it->second;auto [end,ec]=std::from_chars(s.data(),s.data()+s.size(),repeats);
        if(ec!=std::errc{} || end!=s.data()+s.size() || repeats<1 || repeats>16)
            throw std::runtime_error("--deepjsd-repeat must be an integer in [1,16]");
    }
    const auto selected=args.options.find("--deepjsd-device");
    VulkanInstance instance(args.enableValidation,selected==args.options.end()?"":selected->second);
    DeepJSD::Evaluator evaluator(instance,shaders,model); // model read/hash once per invocation
    std::cout<<"Selected device: "<<instance.selectedDevice<<'\n'<<std::setprecision(17);
    for(unsigned run=0;run<repeats;run++) for(const auto& match:matches) {
        DeepJSD::GpuExecutionCounters preparationCounters;
        DeepJSD::RuntimeCounterScope preparationScope(preparationCounters);
        const auto reference=DeepJSD::prepareImage(match.refPath);
        const auto distorted=DeepJSD::prepareImage(match.testPath);
        if(args.verbose) std::cout<<"DeepJSD reference="<<match.refPath<<" distorted="<<match.testPath
            <<" RGB8/255 NCHW shape=1,3,"<<reference.preparedHeight<<','<<reference.preparedWidth
            <<" downsample="<<reference.factor<<'\n';
        DeepJSD::MetricTrace trace;
        std::filesystem::path diagnosticDir;
        if(auto it=args.options.find("--deepjsd-diagnostics");it!=args.options.end()) {
            if(repeats!=1 || matches.size()!=1)throw std::runtime_error("Diagnostics require one pair and one evaluation");
            diagnosticDir=it->second;
            if(diagnosticDir.empty() || !std::filesystem::create_directory(diagnosticDir))throw std::runtime_error("Diagnostic directory must be new");
            trace=[diagnosticDir](const std::string& name,std::span<const float> values,const std::vector<uint32_t>& shape) {
                std::ofstream f(diagnosticDir/(name+".f32"),std::ios::binary);f.write(reinterpret_cast<const char*>(values.data()),std::streamsize(values.size_bytes()));
                if(!f)throw std::runtime_error("Diagnostic export failed");
                std::ofstream manifest(diagnosticDir/"tensors.tsv",std::ios::app);manifest<<name<<'\t'<<values.size();for(auto d:shape)manifest<<'\t'<<d;manifest<<'\n';
            };
        }
        if(args.options.contains("--deepjsd-preprocess-only")) {
            if(!trace)throw std::runtime_error("Preprocess-only requires diagnostics");
            evaluator.diagnosePreprocessing(reference,trace);
            auto cpu=DeepJSD::prepareImageCpuReference(match.refPath);trace("cpp_cpu_prepared",cpu.prepared,{1,3,cpu.preparedHeight,cpu.preparedWidth});
            std::cout<<"DEEPJSD_RUNTIME_COUNTERS={\"evaluation\":1,\"counters\":";DeepJSD::writeRuntimeCountersJson(std::cout,evaluator.counters());std::cout<<"}\n";
            continue;
        }
        const auto result=evaluator.evaluate(reference,distorted,trace);
        if(!std::isfinite(result.raw) || !std::isfinite(result.score)) throw std::runtime_error("DeepJSD returned a nonfinite result");
        std::cout<<"DeepJSD: "<<result.score<<" raw="<<result.raw<<" evaluation="<<run+1<<'\n';
        std::cout<<"DEEPJSD_RUNTIME_COUNTERS={\"evaluation\":"<<run+1<<",\"counters\":";
        DeepJSD::writeRuntimeCountersJson(std::cout,evaluator.counters());
        std::cout<<",\"model_initialization\":";
        DeepJSD::writeRuntimeCountersJson(std::cout,evaluator.modelInitializationCounters());
        std::cout<<"}\n";
    }
    return 0;
}
}
