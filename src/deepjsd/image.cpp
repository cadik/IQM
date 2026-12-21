#include <IQM/deepjsd/evaluator.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#define STBI_MAX_DIMENSIONS 16384
#include <stb_image.h>

namespace IQM::DeepJSD {
PreparedImage prepareImage(const std::filesystem::path& path) {
    std::ifstream f(path,std::ios::binary);std::array<unsigned char,26> header{};
    f.read(reinterpret_cast<char*>(header.data()),header.size());
    constexpr std::array<unsigned char,8> signature{137,80,78,71,13,10,26,10};
    if(!f || !std::equal(signature.begin(),signature.end(),header.begin()) || header[24]!=8 || header[25]!=2)
        throw std::runtime_error("DeepJSD supported decode profile requires 8-bit RGB PNG");
    int w=0,h=0,channels=0;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> data(stbi_load(path.string().c_str(),&w,&h,&channels,3),stbi_image_free);
    if(!data || w<=0 || h<=0 || uint64_t(w)*h*3>64*1024*1024)
        throw std::runtime_error("PNG decode failed or decoded tensor exceeds supported bounds");
    PreparedImage image{};image.width=uint32_t(w);image.height=uint32_t(h);
    image.rgb.assign(data.get(),data.get()+size_t(w)*h*3);
    uint32_t longest=std::max(image.width,image.height),q=longest/256,r=longest%256;
    image.factor=std::max(1u,q+uint32_t(r>128 || (r==128 && (q&1))));
    image.preparedWidth=image.width/image.factor;image.preparedHeight=image.height/image.factor;
    if(image.preparedWidth<=64 || image.preparedHeight<=64)
        throw std::runtime_error("Prepared geometry rounds deepest metric window to zero; supported H/W must exceed 64");
    return image;
}
PreparedImage prepareImageCpuReference(const std::filesystem::path& path) {
    auto image=prepareImage(path);
    std::vector<float> normalized(size_t(image.width)*image.height*3);
    recordCpuNormalization();
    for(uint32_t c=0;c<3;c++) for(uint32_t y=0;y<image.height;y++) for(uint32_t x=0;x<image.width;x++)
        normalized[(size_t(c)*image.height+y)*image.width+x]=float(image.rgb[(size_t(y)*image.width+x)*3+c])/255.f;
    if(image.factor==1) {image.prepared=std::move(normalized);return image;}
    recordCpuDownsampling();
    image.prepared.resize(size_t(3)*image.preparedHeight*image.preparedWidth);
    const float weight=1.f/float(image.factor*image.factor);
    for(uint32_t c=0;c<3;c++) for(uint32_t y=0;y<image.preparedHeight;y++) for(uint32_t x=0;x<image.preparedWidth;x++) {
        float sum=0.f;
        for(uint32_t ky=0;ky<image.factor;ky++) for(uint32_t kx=0;kx<image.factor;kx++)
            sum=std::fma(normalized[(size_t(c)*image.height+y*image.factor+ky)*image.width+x*image.factor+kx],weight,sum);
        image.prepared[(size_t(c)*image.preparedHeight+y)*image.preparedWidth+x]=sum;
    }
    return image;
}
}
