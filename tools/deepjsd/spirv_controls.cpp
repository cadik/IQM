// Preserve single-rounding math primitive residuals on the validated driver.
// Operates only on DeepJSD build outputs, never on upstream/HDR shader packs.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>
int main(int argc,char** argv) {try {
    if(argc!=3)throw std::runtime_error("Usage: spirv-controls input.raw.spv output.spv");
    if(std::filesystem::equivalent(std::filesystem::path(argv[1]).parent_path(),std::filesystem::path(argv[2]).parent_path()) && std::string(argv[1])==argv[2])
        throw std::runtime_error("Distinct input/output required");
    std::ifstream in(argv[1],std::ios::binary|std::ios::ate);auto bytes=in.tellg();
    if(bytes<20 || bytes%4)throw std::runtime_error("Invalid SPIR-V size");
    std::vector<uint32_t> words(size_t(bytes)/4);in.seekg(0);in.read(reinterpret_cast<char*>(words.data()),bytes);
    if(!in || words[0]!=0x07230203u)throw std::runtime_error("Invalid SPIR-V header");
    std::set<uint32_t> imports,targets,decorated;size_t insert=0;
    for(size_t p=5;p<words.size();) {
        uint32_t count=words[p]>>16,op=words[p]&65535u;
        if(!count || p+count>words.size())throw std::runtime_error("Invalid SPIR-V instruction");
        if(op==11 && count>=3) {
            const char* text=reinterpret_cast<const char*>(words.data()+p+2);
            const size_t limit=(count-2)*4;
            if(std::memchr(text,0,limit) && std::string(text)=="GLSL.std.450")imports.insert(words[p+1]);
        }
        if(op==12 && count>=5 && imports.contains(words[p+3]) && words[p+4]==50)targets.insert(words[p+2]);
        if(op==71 && count>=3 && words[p+2]==42)decorated.insert(words[p+1]);
        if(!insert && op>=19 && op<=39)insert=p;
        p+=count;
    }
    if(!insert)throw std::runtime_error("No SPIR-V type declaration");
    std::vector<uint32_t> annotations;
    for(uint32_t id:targets)if(!decorated.contains(id))annotations.insert(annotations.end(),{(3u<<16)|71u,id,42u});
    words.insert(words.begin()+insert,annotations.begin(),annotations.end());
    std::ofstream out(argv[2],std::ios::binary);out.write(reinterpret_cast<const char*>(words.data()),words.size()*4);
    if(!out)throw std::runtime_error("SPIR-V output failed");
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}}
