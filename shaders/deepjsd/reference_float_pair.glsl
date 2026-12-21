#ifndef IQM_DEEPJSD_FLOAT_PAIR
#define IQM_DEEPJSD_FLOAT_PAIR
// FP32 high/low components; explicit error residuals, not GPU Float64.
vec2 referencePairNormalize(float a,float b) {
    precise float s=a+b,v=s-a;
    precise float e=(a-(s-v))+(b-v);
    return vec2(s,e);
}
vec2 referencePairAdd(vec2 a,vec2 b) {
    precise vec2 s=referencePairNormalize(a.x,b.x);
    precise float e=(s.y+a.y)+b.y;
    return referencePairNormalize(s.x,e);
}
vec2 referencePairMultiply(vec2 a,vec2 b) {
    precise float p=a.x*b.x;
    precise float e=fma(a.x,b.x,-p);
    e=fma(a.y,b.x,e);e=fma(a.x,b.y,e);
    return referencePairNormalize(p,e);
}

#endif
