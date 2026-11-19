// HVX reconstructs bitplanes into HMX lane order and handles conservative
// normal scales; exceptional scales and padding use the DSP scalar fallback.
#ifndef GATE35_DIAGNOSTIC
#define GATE35_DIAGNOSTIC 0
#endif
#ifndef GATE35_ENABLE
#define GATE35_ENABLE 0
#endif
#ifndef GATE35_STATS
#define GATE35_STATS 0
#endif
#ifndef GATE35_NATIVE
#define GATE35_NATIVE 0
#endif
#ifndef GATE35_PACKED
#define GATE35_PACKED 0
#endif
#ifndef GATE35_VECTOR_SIGNS
#define GATE35_VECTOR_SIGNS 0
#endif
#ifndef GATE35_VECTOR_CHECK
#define GATE35_VECTOR_CHECK 0
#endif
#ifndef GATE35_VECTOR_MASK
#define GATE35_VECTOR_MASK 0
#endif
#ifndef GATE35_STAGE0_DIRECT
#define GATE35_STAGE0_DIRECT 0
#endif
#ifndef GATE35_STAGE0_BITS
#define GATE35_STAGE0_BITS 0
#endif
#if GATE35_STAGE0_DIRECT && (!GATE35_NATIVE || !GATE35_PACKED)
#error "GATE35_STAGE0_DIRECT requires native and packed G351 paths"
#endif
#if GATE35_STAGE0_BITS && !GATE35_STAGE0_DIRECT
#error "GATE35_STAGE0_BITS requires GATE35_STAGE0_DIRECT"
#endif
#if GATE35_PACKED && !GATE35_NATIVE
#error "GATE35_PACKED requires GATE35_NATIVE"
#endif
#define GATE35_DSP_ACTIVE (GATE35_DIAGNOSTIC || GATE35_ENABLE)
#if GATE35_DSP_ACTIVE
#if GATE35_VECTOR_CHECK
static inline bool gate35_vector_scales_normal(const uint8_t *p,unsigned valid_n) {
    HVX_Vector check_scale=hvx_vmem(p);
    check_scale=Q6_V_lo_W(Q6_W_vshuff_VVR(check_scale,check_scale,-2));
    HVX_Vector exponents=Q6_V_vand_VV(check_scale,Q6_Vh_vsplat_R(0x7c00));
    HVX_VectorPred low=Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(4<<10),exponents);
    HVX_VectorPred high=Q6_Q_vcmp_gt_VhVh(exponents,Q6_Vh_vsplat_R(24<<10));
    HVX_VectorPred valid=valid_n==32 ? Q6_Q_vcmp_eq_VhVh(exponents,exponents) : Q6_Q_vsetq_R(valid_n*4);
    HVX_Vector bad=Q6_V_vmux_QVV(Q6_Q_and_QQ(valid,Q6_Q_or_QQ(low,high)),Q6_V_vsplat_R(-1),Q6_V_vsplat_R(0));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,64));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,32));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,16));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,8));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,4));
    uint32_t reduced[32] __attribute__((aligned(128)));
    hvx_vmem(reduced)=bad;
    return reduced[0]==0;
}
#endif
#define G35_PLANE(P,J) Q6_V_vor_VV( \
    Q6_Vh_vasl_VhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(planes[P],2*(J)),mask1),(P)), \
    Q6_Vh_vasl_VhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(planes[P],2*(J)),mask2),(P)+3))
#define G35_BUILD(J) Q6_V_vor_VV(G35_PLANE(0,J),G35_PLANE(1,J))
typedef struct { HVX_Vector q0,q1,q2,q3; } gate35_quad;
static inline gate35_quad gate35_unpack_quad(const uint8_t *src) {
    HVX_Vector planes[2] = { hvx_vmem(src), hvx_vmem(src + 128) };
    const HVX_Vector mask1 = Q6_Vb_vsplat_R(1), mask2 = Q6_Vb_vsplat_R(2);
    HVX_Vector o0=G35_BUILD(0), o1=G35_BUILD(1), o2=G35_BUILD(2), o3=G35_BUILD(3);
    HVX_VectorPair a=Q6_W_vshuff_VVR(o1,o0,-32), b=Q6_W_vshuff_VVR(o3,o2,-32);
    HVX_VectorPair c=Q6_W_vshuff_VVR(Q6_V_lo_W(b),Q6_V_lo_W(a),-64);
    HVX_VectorPair d=Q6_W_vshuff_VVR(Q6_V_hi_W(b),Q6_V_hi_W(a),-64);
    gate35_quad q={Q6_V_lo_W(c),Q6_V_hi_W(c),Q6_V_lo_W(d),Q6_V_hi_W(d)};
    return q;
}
static void gate35_unpack(const uint8_t *src, int16_t *values) {
    gate35_quad quad=gate35_unpack_quad(src);
    HVX_Vector q[4]={quad.q0,quad.q1,quad.q2,quad.q3};
    for (unsigned j=0;j<4;++j) {
        HVX_Vector lo=Q6_V_vand_VV(q[j],Q6_Vb_vsplat_R(15));
        HVX_Vector hi=Q6_Vub_vlsr_VubR(q[j],4);
        HVX_VectorPair z=Q6_W_vshuff_VVR(hi,lo,-1);
        HVX_VectorPair x=Q6_Wh_vunpack_Vb(Q6_V_lo_W(z));
        HVX_VectorPair y=Q6_Wh_vunpack_Vb(Q6_V_hi_W(z));
        hvx_vmem(values+j*256+0)=Q6_V_lo_W(x);
        hvx_vmem(values+j*256+64)=Q6_V_hi_W(x);
        hvx_vmem(values+j*256+128)=Q6_V_lo_W(y);
        hvx_vmem(values+j*256+192)=Q6_V_hi_W(y);
    }
}
// Expand one four-K group to HMX-ordered halfwords, remaining in HVX registers.
typedef struct { HVX_Vector v0,v1,v2,v3; } gate35_four;
static inline gate35_four gate35_expand_group(HVX_Vector q) {
    HVX_Vector lo=Q6_V_vand_VV(q,Q6_Vb_vsplat_R(15));
    HVX_Vector hi=Q6_Vub_vlsr_VubR(q,4);
    HVX_VectorPair z=Q6_W_vshuff_VVR(hi,lo,-1);
    HVX_VectorPair x=Q6_Wh_vunpack_Vb(Q6_V_lo_W(z));
    HVX_VectorPair y=Q6_Wh_vunpack_Vb(Q6_V_hi_W(z));
    gate35_four r={Q6_V_lo_W(x),Q6_V_hi_W(x),Q6_V_lo_W(y),Q6_V_hi_W(y)};
    return r;
}
#if GATE35_NATIVE
#define G35_PRODUCT(V) Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(V),native_scale))
#else
static inline HVX_Vector gate35_fp32_product(HVX_Vector v,HVX_Vector abs_scale) {
    HVX_VectorPair prod=Q6_Wsf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v),abs_scale);
    HVX_Vector lo=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(prod),Q6_V_vsplat_R(0x3e000000)));
    HVX_Vector hi=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(prod),Q6_V_vsplat_R(0x3e000000)));
    return Q6_V_vor_VV(mixg32_normal_half_bits(lo),Q6_Vw_vasl_VwR(mixg32_normal_half_bits(hi),16));
}
#define G35_PRODUCT(V) gate35_fp32_product((V),abs_scale)
#endif
#define G35_EMIT(S,IDX,B,C1,C2) do { \
    if (2*(IDX) >= valid_k) { hvx_vmem(out+(IDX)*64)=Q6_V_vsplat_R(0); } else { \
        HVX_Vector v=Q6_Vh_vsub_VhVh((B),Q6_Vh_vsplat_R(2)); \
        v=Q6_Vh_vasl_VhR(v,3); \
        v=Q6_V_vmux_QVV(neg,Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(0),v),v); \
        if ((S)>=1) { HVX_Vector a=Q6_Vh_vsub_VhVh(Q6_Vh_vasl_VhR((C1),1),Q6_Vh_vsplat_R(3)); \
            v=Q6_Vh_vadd_VhVh(v,Q6_Vh_vasl_VhR(a,1)); } \
        if ((S)>=2) { HVX_Vector a=Q6_Vh_vsub_VhVh(Q6_Vh_vasl_VhR((C2),1),Q6_Vh_vsplat_R(3)); \
            v=Q6_Vh_vadd_VhVh(v,a); } \
        HVX_Vector result=G35_PRODUCT(v); \
        hvx_vmem(out+(IDX)*64)=Q6_V_vand_VV(result,valid_n); \
    } \
} while (0)
#define G35_GROUP(S,J) do { \
    gate35_four b=gate35_expand_group(base.q##J); \
    gate35_four r1, r2; \
    if ((S)>=1) r1=gate35_expand_group(c1.q##J); \
    if ((S)>=2) r2=gate35_expand_group(c2.q##J); \
    G35_EMIT(S,4*(J)+0,b.v0,r1.v0,r2.v0); \
    G35_EMIT(S,4*(J)+1,b.v1,r1.v1,r2.v1); \
    G35_EMIT(S,4*(J)+2,b.v2,r1.v2,r2.v2); \
    G35_EMIT(S,4*(J)+3,b.v3,r1.v3,r2.v3); \
} while (0)
#define G35_DEFINE_STAGE(S) \
static inline void gate35_normal_stage##S(const uint8_t *p,__fp16 *out, HVX_Vector abs_scale, \
                                           HVX_VectorPred neg,HVX_Vector valid_n,unsigned valid_k) { \
    G35_NATIVE_SETUP \
    gate35_quad base=gate35_unpack_quad(p),c1,c2; \
    if ((S)>=1) c1=gate35_unpack_quad(p+256); \
    if ((S)>=2) c2=gate35_unpack_quad(p+512); \
    G35_GROUP(S,0); G35_GROUP(S,1); G35_GROUP(S,2); G35_GROUP(S,3); \
}
#if GATE35_NATIVE
// Invalid N lanes are masked later. Substitute a normal scale before subtracting
// the exponent so that they cannot inject NaNs into vector arithmetic.
#define G35_NATIVE_SETUP \
    HVX_Vector safe_scale=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(valid_n,Q6_Vh_vsplat_R(0)),Q6_Vh_vsplat_R(0x1000),abs_scale); \
    HVX_Vector native_scale=Q6_Vh_vsub_VhVh(safe_scale,Q6_Vh_vsplat_R(3<<10));
#else
#define G35_NATIVE_SETUP
#endif
G35_DEFINE_STAGE(0)
G35_DEFINE_STAGE(1)
G35_DEFINE_STAGE(2)
#undef G35_DEFINE_STAGE
#undef G35_NATIVE_SETUP
#undef G35_GROUP
#undef G35_EMIT
#undef G35_PRODUCT

#if GATE35_PACKED
// The low 32 halfwords in the staged scale vector are the N-lane scales.
// Pack their signs and broadcast the first 32 bytes four times to match the
// four N-lane groups in each packed-code vector.
static inline HVX_Vector gate35_vector_byte_signs(HVX_Vector scale_raw) {
    HVX_Vector signs=Q6_Vh_vasr_VhR(scale_raw,15);
    HVX_Vector bytes=Q6_Vb_vpack_VhVh_sat(signs,signs);
    HVX_Vector pair=Q6_V_lo_W(Q6_W_vshuff_VVR(bytes,bytes,-32));
    return Q6_V_lo_W(Q6_W_vshuff_VVR(pair,pair,-64));
}
// Each packed nibble contains one independent two-bit value. Form signed
// coefficients separately in byte lanes before the HMX shuffle/unpack, so no
// arithmetic carries can leak between nibbles.
static inline HVX_Vector gate35_byte_coeff(HVX_Vector b,HVX_Vector c1,HVX_Vector c2,
                                           HVX_Vector sign,unsigned stage) {
    HVX_Vector x=Q6_Vb_vsub_VbVb(b,Q6_Vb_vsplat_R(2));
    x=Q6_Vb_vadd_VbVb(x,x); x=Q6_Vb_vadd_VbVb(x,x); x=Q6_Vb_vadd_VbVb(x,x);
    x=Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(x,sign),sign);
    if (stage>=1) {
        HVX_Vector y=Q6_Vb_vadd_VbVb(c1,c1);
        y=Q6_Vb_vsub_VbVb(y,Q6_Vb_vsplat_R(3));
        x=Q6_Vb_vadd_VbVb(x,Q6_Vb_vadd_VbVb(y,y));
    }
    if (stage>=2) {
        HVX_Vector y=Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(c2,c2),Q6_Vb_vsplat_R(3));
        x=Q6_Vb_vadd_VbVb(x,y);
    }
    return x;
}
#define G35_BYTE_OUT(IDX,V) do { \
    if (2*(IDX) >= valid_k) hvx_vmem(out+(IDX)*64)=Q6_V_vsplat_R(0); \
    else { HVX_Vector result=Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(V),native_scale)); \
           hvx_vmem(out+(IDX)*64)=Q6_V_vand_VV(result,valid_n); } \
} while (0)
#define G35_BYTE_GROUP(S,J) do { \
    HVX_Vector blo=Q6_V_vand_VV(base.q##J,nibble),bhi=Q6_Vub_vlsr_VubR(base.q##J,4); \
    HVX_Vector l1=Q6_V_vsplat_R(0),h1=l1,l2=l1,h2=l1; \
    if ((S)>=1) { l1=Q6_V_vand_VV(c1.q##J,nibble); h1=Q6_Vub_vlsr_VubR(c1.q##J,4); } \
    if ((S)>=2) { l2=Q6_V_vand_VV(c2.q##J,nibble); h2=Q6_Vub_vlsr_VubR(c2.q##J,4); } \
    HVX_Vector lo=gate35_byte_coeff(blo,l1,l2,byte_sign,S); \
    HVX_Vector hi=gate35_byte_coeff(bhi,h1,h2,byte_sign,S); \
    HVX_VectorPair z=Q6_W_vshuff_VVR(hi,lo,-1); \
    HVX_VectorPair a=Q6_Wh_vunpack_Vb(Q6_V_lo_W(z)); \
    HVX_VectorPair b=Q6_Wh_vunpack_Vb(Q6_V_hi_W(z)); \
    G35_BYTE_OUT(4*(J)+0,Q6_V_lo_W(a)); G35_BYTE_OUT(4*(J)+1,Q6_V_hi_W(a)); \
    G35_BYTE_OUT(4*(J)+2,Q6_V_lo_W(b)); G35_BYTE_OUT(4*(J)+3,Q6_V_hi_W(b)); \
} while (0)
#define G35_BYTE_STAGE(S) \
static inline void gate35_byte_stage##S(const uint8_t *p,__fp16 *out,HVX_Vector abs_scale, \
                                         HVX_Vector valid_n,unsigned valid_k,HVX_Vector byte_sign) { \
    HVX_Vector safe=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(valid_n,Q6_Vh_vsplat_R(0)),Q6_Vh_vsplat_R(0x1000),abs_scale); \
    HVX_Vector native_scale=Q6_Vh_vsub_VhVh(safe,Q6_Vh_vsplat_R(3<<10)); \
    const HVX_Vector nibble=Q6_Vb_vsplat_R(15); \
    gate35_quad base=gate35_unpack_quad(p),c1,c2; \
    if ((S)>=1) c1=gate35_unpack_quad(p+256); \
    if ((S)>=2) c2=gate35_unpack_quad(p+512); \
    G35_BYTE_GROUP(S,0); G35_BYTE_GROUP(S,1); G35_BYTE_GROUP(S,2); G35_BYTE_GROUP(S,3); \
}
G35_BYTE_STAGE(0)
G35_BYTE_STAGE(1)
G35_BYTE_STAGE(2)
#undef G35_BYTE_STAGE
#undef G35_BYTE_GROUP
#undef G35_BYTE_OUT
#endif
#if GATE35_STAGE0_DIRECT
// In the conservative normal-scale range d*(b-2) is exactly representable
// before its final binary16 conversion. Match r12's +0 for coefficient zero.
#if GATE35_STAGE0_BITS
// For exp 4..24, |2*d| remains finite and normal, and is exact in FP16.
static inline HVX_Vector gate35_stage0_lookup(HVX_Vector code,HVX_Vector scale) {
    HVX_Vector negd=Q6_V_vxor_VV(scale,Q6_Vh_vsplat_R(0x8000));
    HVX_Vector neg2d=Q6_V_vxor_VV(Q6_Vh_vadd_VhVh(scale,Q6_Vh_vsplat_R(0x0400)),Q6_Vh_vsplat_R(0x8000));
    HVX_Vector result=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(code,Q6_Vh_vsplat_R(0)),neg2d,Q6_V_vsplat_R(0));
    result=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(code,Q6_Vh_vsplat_R(1)),negd,result);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(code,Q6_Vh_vsplat_R(3)),scale,result);
}
#define G35_STAGE0_PRODUCT(V) gate35_stage0_lookup((V),safe_scale)
#else
#define G35_STAGE0_PRODUCT(V) gate35_stage0_native((V),safe_scale)
static inline HVX_Vector gate35_stage0_native(HVX_Vector code,HVX_Vector scale) {
    HVX_Vector coeff=Q6_Vh_vsub_VhVh(code,Q6_Vh_vsplat_R(2));
    HVX_Vector product=Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(coeff),scale));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(coeff,Q6_Vh_vsplat_R(0)),Q6_V_vsplat_R(0),product);
}
#endif
#define G35_STAGE0_OUT(IDX,V) do { \
    if (2*(IDX)>=valid_k) hvx_vmem(out+(IDX)*64)=Q6_V_vsplat_R(0); \
    else { \
        HVX_Vector product=G35_STAGE0_PRODUCT(V); \
        hvx_vmem(out+(IDX)*64)=Q6_V_vand_VV(product,valid_n); \
    } \
} while(0)
#define G35_STAGE0_GROUP(J) do { \
    gate35_four q=gate35_expand_group(base.q##J); \
    G35_STAGE0_OUT(4*(J)+0,q.v0); G35_STAGE0_OUT(4*(J)+1,q.v1); \
    G35_STAGE0_OUT(4*(J)+2,q.v2); G35_STAGE0_OUT(4*(J)+3,q.v3); \
} while(0)
static inline void gate35_direct_stage0(const uint8_t *p,__fp16 *out,HVX_Vector signed_scale,
                                        HVX_Vector valid_n,unsigned valid_k) {
    HVX_Vector safe_scale=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(valid_n,Q6_Vh_vsplat_R(0)),
                                         Q6_Vh_vsplat_R(0x1000),signed_scale);
    gate35_quad base=gate35_unpack_quad(p);
    G35_STAGE0_GROUP(0); G35_STAGE0_GROUP(1); G35_STAGE0_GROUP(2); G35_STAGE0_GROUP(3);
}
#undef G35_STAGE0_GROUP
#undef G35_STAGE0_OUT
#undef G35_STAGE0_PRODUCT
#endif
static void dequantize_tiled_weight_to_fp16_task_gate35(
        const tiled_dequantize_state_t *s, uint32_t first, uint32_t last) {
#if GATE35_STATS
    uint32_t stat_fast=0, stat_padding=0, stat_scale=0;
#endif
    for (uint32_t t=first;t<last;++t) {
        const uint8_t *p=s->src+(size_t)t*1024;
        const __fp16 *sc=(const __fp16 *)(p+768);
        __fp16 *out=s->dst+(size_t)t*1024;
        // For a conservative normal-scale range the base product is exact,
        // every nonzero final value is normal, and no intermediate overflows.
        // Outside this range retain the diagnostic reference below.
        bool normal=true;
        const uint16_t *sb=(const uint16_t *)(p+768);
        (void)sb;
#if GATE35_VECTOR_CHECK
        normal=gate35_vector_scales_normal(p+768,p[833]);
#else
        for (unsigned j=0;j<p[833];++j) {
            unsigned exp=(sb[j]>>10)&31u;
            if (exp<4 || exp>24) normal=false;
        }
#endif
        if (normal) {
#if GATE35_STATS
            ++stat_fast;
#endif
            HVX_Vector scale=hvx_vmem(p+768);
            scale=Q6_V_lo_W(Q6_W_vshuff_VVR(scale,scale,-2));
            HVX_Vector valid_n=Q6_V_vsplat_R(-1);
            if (p[833] != 32) {
#if GATE35_VECTOR_MASK
                valid_n=Q6_V_vmux_QVV(Q6_Q_vsetq_R(p[833]*4),Q6_V_vsplat_R(-1),Q6_V_vsplat_R(0));
#else
                uint16_t lane_mask[64] __attribute__((aligned(128)));
                for (unsigned i=0;i<64;++i) lane_mask[i]=(i/2<p[833])?0xffffu:0;
                valid_n=hvx_vmem(lane_mask);
#endif
            }
#if GATE35_STAGE0_DIRECT
            if (p[832]==0) { gate35_direct_stage0(p,out,scale,valid_n,p[834]); continue; }
#endif
            HVX_Vector abs_scale=Q6_V_vand_VV(scale,Q6_Vh_vsplat_R(0x7fff));
            HVX_VectorPred neg=Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(0),scale);
#if GATE35_PACKED
            (void)neg;
#if GATE35_VECTOR_SIGNS
            HVX_Vector byte_sign=gate35_vector_byte_signs(hvx_vmem(p+768));
#else
            int8_t signs[128] __attribute__((aligned(128)));
            for (unsigned i=0;i<128;++i) signs[i]=(sb[i%32]&0x8000u)?-1:0;
            HVX_Vector byte_sign=hvx_vmem(signs);
#endif
            if (p[832]==0) gate35_byte_stage0(p,out,abs_scale,valid_n,p[834],byte_sign);
            else if (p[832]==1) gate35_byte_stage1(p,out,abs_scale,valid_n,p[834],byte_sign);
            else gate35_byte_stage2(p,out,abs_scale,valid_n,p[834],byte_sign);
#else
            if (p[832]==0) gate35_normal_stage0(p,out,abs_scale,neg,valid_n,p[834]);
            else if (p[832]==1) gate35_normal_stage1(p,out,abs_scale,neg,valid_n,p[834]);
            else gate35_normal_stage2(p,out,abs_scale,neg,valid_n,p[834]);
#endif
            continue;
        }
#if GATE35_STATS
        if (p[833]!=32 || p[834]!=32) ++stat_padding; else ++stat_scale;
#endif
        int16_t b[1024] __attribute__((aligned(128)));
        int16_t c1[1024] __attribute__((aligned(128)));
        int16_t c2[1024] __attribute__((aligned(128)));
        gate35_unpack(p,b);
        if (p[832]>=1) gate35_unpack(p+256,c1);
        if (p[832]>=2) gate35_unpack(p+512,c2);
        for (unsigned i=0;i<1024;++i) {
            unsigned n=(i%64)/2, k=(i/64)*2+(i%2);
            if (n>=p[833] || k>=p[834]) { out[i]=0; continue; }
            float d=(float)sc[n];
            float base=(float)(__fp16)(d*(float)(b[i]-2));
            float absd=d<0 ? -d : d;
            if (p[832]>=1) base += (absd*0.5f)*((float)c1[i]-1.5f);
            if (p[832]>=2) base += (absd*0.25f)*((float)c2[i]-1.5f);
            out[i]=(__fp16)base;
        }
    }
#if GATE35_STATS
    FARF(ALWAYS, "G351 dequant tiles fast=%u padding=%u scale=%u",stat_fast,stat_padding,stat_scale);
#endif
}
#undef G35_BUILD
#undef G35_PLANE
#endif
