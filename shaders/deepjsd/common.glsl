// All offsets/counts are Float32 elements, not bytes. N=1, C-order.
layout(std430, set=0, binding=0) buffer Arena { float v[]; };
layout(push_constant) uniform Params {
    uint c,h,w,hp,wp;
    int left;
    uint m;
    uint ox,oy,ax,by,p,q,lm,kp,kq,js,l2,weight,combined,mean;
} pc;
// GLSL log(0) is undefined; explicitly preserve PyTorch's IEEE -Inf result.
float referenceLog(float x) {
    if(x==0.0) return uintBitsToFloat(0xff800000u);
    if(x<0.0 || isnan(x)) return uintBitsToFloat(0x7fc00000u);
    return log(x);
}
