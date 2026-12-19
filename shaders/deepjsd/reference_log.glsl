#include "reference_float_pair.glsl"
// Natural logarithm in FP32 high/low components; no GPU Float64.
// log(m)=2*atanh((m-1)/(m+1)), m in [0.75,1.5), 12 fixed analytic terms.
// Pre-rounding series remainder <= 2*0.2^25/(25*(1-0.2^2)). No fitting.
vec2 logQuotient(vec2 n,vec2 d) {
 precise float t=1.0/d.x,s=n.x*t;
 precise float u=fma(t,n.x,-s);
 precise float v=fma(-d.y,t,fma(-d.x,t,1.0));
 return vec2(s,fma(s,v,fma(n.y,t,u)));
}
float referenceProbabilityLog(float value) {
 if(value==0.0) return uintBitsToFloat(0xff800000u);
 if(value<0.0 || isnan(value))return uintBitsToFloat(0x7fc00000u);
 if(isinf(value))return value;
 uint bits=floatBitsToUint(value),mant=bits&0x7fffffu;
 int e=int((bits>>23)&255u)-127;
 if(e==-127) {int shift=23-findMSB(mant);mant<<=shift;e=-126-shift;}
 precise float m=uintBitsToFloat(0x3f800000u|(mant&0x7fffffu));
 if(m>=1.5) {m=m*0.5;e++;}
 precise vec2 z=logQuotient(referencePairNormalize(m,-1.0),referencePairNormalize(m,1.0));
 precise vec2 z2=referencePairMultiply(z,z);
 precise vec2 poly=vec2(4.347826167941093445e-02,-8.098457460192776125e-10);
 poly=referencePairAdd(referencePairMultiply(poly,z2),vec2(4.761904850602149963e-02,-8.869738832295581688e-10));
 poly=referencePairAdd(referencePairMultiply(poly,z2),vec2(5.263157933950424194e-02,-3.921358238123673345e-10));
 poly=referencePairAdd(referencePairMultiply(poly,z2),vec2(5.882352963089942932e-02,-2.191347242552765806e-10));
 poly=referencePairAdd(referencePairMultiply(poly,z2),vec2(6.666667014360427856e-02,-3.476937626700760120e-09));
 poly=referencePairAdd(referencePairMultiply(poly,z2),vec2(7.692307978868484497e-02,-2.865607973134842723e-09));
 poly=referencePairAdd(referencePairMultiply(poly,z2),vec2(9.090909361839294434e-02,-2.709302115988521109e-09));
 poly=referencePairAdd(referencePairMultiply(poly,z2),vec2(1.111111119389533997e-01,-8.278422947149977063e-10));
 poly=referencePairAdd(referencePairMultiply(poly,z2),vec2(1.428571492433547974e-01,-6.386212003661739800e-09));
 poly=referencePairAdd(referencePairMultiply(poly,z2),vec2(2.000000029802322388e-01,-2.980232283178452235e-09));
 poly=referencePairAdd(referencePairMultiply(poly,z2),vec2(3.333333432674407959e-01,-9.934107758624577400e-09));
 poly=referencePairAdd(referencePairMultiply(poly,z2),vec2(1.000000000000000000e+00,0.000000000000000000e+00));
 precise vec2 answer=referencePairAdd(referencePairMultiply(referencePairMultiply(z,vec2(2.0,0.0)),poly),referencePairMultiply(vec2(6.931471824645996094e-01,-1.904654212125933554e-09),vec2(float(e),0.0)));
 return answer.x+answer.y;
}
