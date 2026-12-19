// IEEE binary32 round-to-nearest-even quotient, implemented with uint32.
// Used for probabilities: avoids GLSL's implementation-dependent FDiv error.
// Integer long division and guard/sticky rounding; no extra FP precision or CPU.
float referenceDivide(float a,float b) {
    uint aa=floatBitsToUint(a),bb=floatBitsToUint(b);
    uint sign=(aa^bb)&0x80000000u;
    uint ma=aa&0x7fffffu,mb=bb&0x7fffffu;
    int ea=int((aa>>23)&255u),eb=int((bb>>23)&255u);
    if(ea==255 || eb==255 || (eb==0 && mb==0u)) return a/b;
    if(ea==0 && ma==0u) return uintBitsToFloat(sign);
    if(ea==0) {int s=23-findMSB(ma);ma<<=s;ea=1-s;} else ma|=0x800000u;
    if(eb==0) {int s=23-findMSB(mb);mb<<=s;eb=1-s;} else mb|=0x800000u;
    int e=ea-eb+127;
    if(ma<mb) {ma<<=1;e--;}
    uint remainder=ma-mb,q=1u;
    for(uint k=0u;k<23u;k++) {
        remainder<<=1;q<<=1;
        if(remainder>=mb) {remainder-=mb;q|=1u;}
    }
    if(e<=0) {
        int s=1-e;if(s>24) return uintBitsToFloat(sign);
        uint lower=q&((1u<<s)-1u),upper=q>>s,halfway=1u<<(s-1);
        if(lower>halfway || (lower==halfway && (remainder!=0u || (upper&1u)!=0u))) upper++;
        return uintBitsToFloat(sign|upper);
    }
    uint twice=remainder<<1;
    if(twice>mb || (twice==mb && (q&1u)!=0u)) q++;
    if(q==0x1000000u) {q>>=1;e++;}
    if(e>=255) return uintBitsToFloat(sign|0x7f800000u);
    return uintBitsToFloat(sign|(uint(e)<<23)|(q&0x7fffffu));
}
