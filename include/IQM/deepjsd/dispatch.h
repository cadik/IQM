#pragma once
#include <array>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
namespace IQM::DeepJSD {
// Tile a linear workgroup domain without changing the logical element order.
inline std::array<uint32_t,3> dispatchGrid(uint64_t groups,std::array<uint32_t,3> limits) {
    if(!groups || !limits[0] || !limits[1] || !limits[2]) throw std::runtime_error("Invalid dispatch domain");
    const uint64_t x=std::min<uint64_t>(groups,limits[0]);
    const uint64_t rows=groups/x+uint64_t(groups%x!=0),y=std::min<uint64_t>(rows,limits[1]);
    const uint64_t z=rows/y+uint64_t(rows%y!=0);
    if(z>limits[2]) throw std::runtime_error("Dispatch exceeds three-dimensional device capacity");
    return {uint32_t(x),uint32_t(y),uint32_t(z)};
}
}
