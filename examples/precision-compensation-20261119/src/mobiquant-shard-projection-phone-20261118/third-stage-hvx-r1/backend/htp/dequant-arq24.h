// Exact binary16 times integer in [-8,7], including subnormals and ties.
// This correctness path is deliberately independent of qfloat rounding.
static inline uint16_t arq24_scale_scalar(uint16_t scale, int coeff) {
    const unsigned sign=(scale&0x8000u)^(coeff<0?0x8000u:0);
    const unsigned exp=(scale>>10)&31u, frac=scale&1023u;
    uint64_t value=(uint64_t)(exp?1024u+frac:frac)*(unsigned)(coeff<0?-coeff:coeff);
    if (exp) value<<=exp-1;
    if (value<1024) return (uint16_t)(sign|value);
    unsigned len=0; for (uint64_t q=value;q;q>>=1) ++len;
    unsigned shift=len-11; uint64_t mant=value>>shift;
    if (shift) {
        const uint64_t rem=value&(((uint64_t)1<<shift)-1), half=(uint64_t)1<<(shift-1);
        if (rem>half || (rem==half && (mant&1))) ++mant;
    }
    if (mant>=2048) { mant>>=1; ++shift; }
    if (shift+1>=31) return (uint16_t)(sign|0x7c00u);
    return (uint16_t)(sign|((shift+1)<<10)|(mant-1024));
}
static inline HVX_Vector arq24_scale_codes_exact(HVX_Vector scale,HVX_Vector coeff) {
    uint16_t scales[64] __attribute__((aligned(128)));
    int16_t codes[64] __attribute__((aligned(128)));
    uint16_t output[64] __attribute__((aligned(128)));
    hvx_vmem(scales)=scale; hvx_vmem(codes)=coeff;
    for (unsigned i=0;i<64;++i) output[i]=arq24_scale_scalar(scales[i],codes[i]);
    return hvx_vmem(output);
}
// Native qfloat agrees for every finite normal and signed zero. Nonzero
// subnormals need the exact path; compute the guard once per scale vector.
static inline bool arq24_scales_native_safe(HVX_Vector scale) {
    const HVX_Vector z=Q6_V_vsplat_R(0);
    const HVX_Vector mag=Q6_V_vand_VV(scale,Q6_Vh_vsplat_R(0x7fff));
    const HVX_Vector exp=Q6_V_vand_VV(mag,Q6_Vh_vsplat_R(0x7c00));
    const HVX_VectorPred sub=Q6_Q_and_QQ(Q6_Q_vcmp_eq_VhVh(exp,z),Q6_Q_not_Q(Q6_Q_vcmp_eq_VhVh(mag,z)));
    HVX_Vector bad=Q6_V_vmux_QVV(sub,Q6_V_vsplat_R(-1),z);
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,64));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,32));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,16));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,8));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,4));
    uint32_t reduced[32] __attribute__((aligned(128)));
    hvx_vmem(reduced)=bad;
    return reduced[0]==0;
}
static inline HVX_Vector arq24_scale_codes(HVX_Vector scale,HVX_Vector coeff,bool native_safe) {
    return native_safe ? Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(coeff),scale))
                       : arq24_scale_codes_exact(scale,coeff);
}
// One staged slot per physical tile. Map selects the native Q2 or Q4 source;
// Q4 replaces Q2, it is not a residual. Q4 wire: two K nibbles per byte,
// cp*32+row, low nibble first; scales A/B at offsets 512/576.
static void dequantize_tiled_weight_to_fp16_task_arq24(
        const tiled_dequantize_state_t *s, uint32_t first, uint32_t last) {
    const HVX_Vector mask=Q6_Vb_vsplat_R(15), eight=Q6_Vb_vsplat_R(8);
    const uint32_t full_k_tiles=(uint32_t)(s->row_stride*8/s->tile_size);
    for (uint32_t t=first;t<last;++t) {
        if (s->arq24_map[s->residual_first_tile+t]==UINT32_MAX) {
            dequantize_tiled_weight_to_fp16_task_arq2(s,t,t+1);
            continue;
        }
        const uint8_t *p=s->src+(size_t)t*640;
        const uint32_t kt=(uint32_t)((s->residual_first_tile+t)%full_k_tiles);
        const uint32_t phys=kt*32, cut=32-(((phys/352)*344+phys%352)%32);
        const HVX_Vector packed_scales=hvx_vmem(p+512);
        const HVX_Vector a=Q6_V_lo_W(Q6_W_vshuff_VVR(packed_scales,packed_scales,-2));
        const HVX_Vector rot=Q6_V_vror_VR(packed_scales,64);
        const HVX_Vector b=s->weight_type==HTP_TYPE_ARQ2_SPLIT ? Q6_V_lo_W(Q6_W_vshuff_VVR(rot,rot,-2)) : a;
        const bool a_safe=arq24_scales_native_safe(a);
        const bool b_safe=s->weight_type==HTP_TYPE_ARQ2_SPLIT ? arq24_scales_native_safe(b) : a_safe;
        __fp16 *out=s->dst+(size_t)t*1024;
        for (unsigned block=0;block<4;++block) {
            const HVX_Vector packed=hvx_vmem(p+block*128);
            const HVX_Vector lo=Q6_Vb_vsub_VbVb(Q6_V_vand_VV(packed,mask),eight);
            const HVX_Vector hi=Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(packed,4),eight);
            const HVX_VectorPair interleaved=Q6_W_vshuff_VVR(hi,lo,-1);
            const HVX_Vector parts[2]={Q6_V_lo_W(interleaved),Q6_V_hi_W(interleaved)};
            for (unsigned part=0;part<2;++part) {
                const HVX_VectorPair unpacked=Q6_Wh_vunpack_Vb(parts[part]);
                for (unsigned pair=0;pair<2;++pair) {
                    const unsigned local_k=block*8+part*4+pair*2;
                    const HVX_Vector v=pair?Q6_V_hi_W(unpacked):Q6_V_lo_W(unpacked);
                    const HVX_Vector scale=local_k<cut?a:b;
                    const HVX_Vector result=arq24_scale_codes(scale,v,local_k<cut?a_safe:b_safe);
                    hvx_vmem(out+block*256+part*128+pair*64)=result;
                }
            }
        }
    }
}
