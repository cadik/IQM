// FP32 sqrt rounding refinement for positive normal inputs.
// No fitted constants: compare the exact input with squared midpoints between
// adjacent FP32 candidates, using a 25x25-bit integer product (two uint words).
// The initial Vulkan sqrt estimate is retained only to choose a nearby bin.
// Intended pool domain: x = nonnegative filtered square + original 1e-12.
int sqrtCompareMidpoint(float x,uint below) {
    uint ex=(floatBitsToUint(x)>>23)&255u;
    uint mx=(floatBitsToUint(x)&0x7fffffu)|0x800000u;
    uint es=(below>>23)&255u;
    uint ms=(below&0x7fffffu)|0x800000u;
    uint mid=2u*ms+1u,hi,lo;
    umulExtended(mid,mid,hi,lo);
    uint shift=ex-2u*es+152u;
    // Around sqrt(x), shift is 25 or 26, or an adjacent exponent's 23..28.
    uint xl=mx<<shift,xh=mx>>(32u-shift);
    if(xh<hi || (xh==hi && xl<lo)) return -1;
    if(xh>hi || (xh==hi && xl>lo)) return 1;
    return 0;
}
float referenceSqrt(float x) {
    if(x==0.0 || isinf(x)) return sqrt(x);
    if(x<0.0 || isnan(x)) return uintBitsToFloat(0x7fc00000u);
    uint candidate=floatBitsToUint(sqrt(x));
    // Vulkan's non-relaxed sqrt bound is a few ULPs; eight neighbor steps
    // safely cover that bound without changing the selected mathematical root.
    for(uint k=0u;k<8u;k++) {
        int upper=sqrtCompareMidpoint(x,candidate);
        if(upper>0 || (upper==0 && (candidate&1u)!=0u)) {candidate++;continue;}
        int lower=sqrtCompareMidpoint(x,candidate-1u);
        if(lower<0 || (lower==0 && (candidate&1u)!=0u)) {candidate--;continue;}
        break;
    }
    return uintBitsToFloat(candidate);
}
