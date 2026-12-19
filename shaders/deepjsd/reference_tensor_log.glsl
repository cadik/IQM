#ifndef IQM_DEEPJSD_TENSOR_LOG
#define IQM_DEEPJSD_TENSOR_LOG
// Copyright (C) 2024 Intel Corporation. SPDX-License-Identifier: MIT
// Scalar GLSL port of Intel IGC IMF FP32 ln_s_ha.cl normal-input path.
// Matches the pinned MKL VML_HA kernel's coefficients and operation order.
float referenceTensorLog(float value) {
    uint bits=floatBitsToUint(value), magnitude=bits&0x7fffffffu;
    if(magnitude==0u) return uintBitsToFloat(0xff800000u);
    if((bits&0x80000000u)!=0u) return uintBitsToFloat(0x7fc00000u);
    if(magnitude>=0x7f800000u) return value;
    // Normalize subnormals by integer bits, never by floating comparisons or
    // arithmetic that a device may flush to zero. log(x)=log(m)+e*ln(2).
    int shift=0;
    if(magnitude<0x00800000u) {
        shift=23-findMSB(magnitude);
        bits=0x00800000u|((magnitude<<shift)&0x007fffffu);
    }
    int reduction=int(bits)-int(0x3f2aaaabu);
    int exponent=(reduction>>23)-shift;
    precise float mantissa=uintBitsToFloat(uint(reduction&0x7fffff)+0x3f2aaaabu);
    precise float r=mantissa-1.0;
    precise float p=fma(uintBitsToFloat(0xbe0402c8u),r,uintBitsToFloat(0x3e0f335du));
    p=fma(p,r,uintBitsToFloat(0xbdf9889eu));
    p=fma(p,r,uintBitsToFloat(0x3e0f6b8cu));
    p=fma(p,r,uintBitsToFloat(0xbe2acee6u));
    p=fma(p,r,uintBitsToFloat(0x3e4ce814u));
    p=fma(p,r,uintBitsToFloat(0xbe7fff78u));
    p=fma(p,r,uintBitsToFloat(0x3eaaaa83u));
    p=fma(p,r,uintBitsToFloat(0xbf000000u));
    precise float product=p*r;
    precise float polynomial=fma(product,r,r);
    precise float low=fma(float(exponent),uintBitsToFloat(0x35bfbe8eu),polynomial);
    return fma(float(exponent),uintBitsToFloat(0x3f317200u),low);
}

#endif
