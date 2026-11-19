// AutoRound asymmetric code: 32x32 code tile, then FP16 row scales.
// SPLIT adds a second set of row scales for the original unpadded groups.
// Decode codes with HVX into HMX order; operate on the FP16 bit pattern so
// subnormals and the overflow boundary are independent of qfloat rounding.
static inline HVX_Vector arq2_scale_codes(HVX_Vector scale, HVX_Vector code) {
    const HVX_Vector zero=Q6_V_vsplat_R(0), two=Q6_Vh_vsplat_R(2);
    const HVX_Vector signbit=Q6_Vh_vsplat_R(0x8000), magmask=Q6_Vh_vsplat_R(0x7fff);
    const HVX_Vector magnitude=Q6_V_vand_VV(scale,magmask);
    const HVX_Vector exponent=Q6_V_vand_VV(magnitude,Q6_Vh_vsplat_R(0x7c00));
    const HVX_Vector doubled=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(exponent,zero),
        Q6_Vh_vasl_VhR(magnitude,1),
        Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(exponent,Q6_Vh_vsplat_R(0x7800)),
            Q6_Vh_vsplat_R(0x7c00),Q6_Vh_vadd_VhVh(magnitude,Q6_Vh_vsplat_R(0x400))));
    const HVX_Vector resultmag=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(code,zero),doubled,
        Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(code,two),zero,magnitude));
    const HVX_Vector sign=Q6_V_vxor_VV(Q6_V_vand_VV(scale,signbit),
        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(two,code),signbit,zero));
    return Q6_V_vor_VV(resultmag,sign);
}

static void dequantize_tiled_weight_to_fp16_task_arq2(
        const tiled_dequantize_state_t *s, uint32_t first, uint32_t last) {
    const HVX_Vector mask = Q6_Vb_vsplat_R(3);
    for (uint32_t t = first; t < last; ++t) {
        const uint8_t *p = s->src + (size_t)t * s->aligned_tile_size;
        const uint32_t full_k_tiles = (uint32_t)(s->row_stride * 8 / s->tile_size);
        const uint32_t kt = (uint32_t)((s->residual_first_tile + t) % full_k_tiles);
        const uint32_t phys = kt * 32, h = phys / 352, within = phys % 352;
        const uint32_t cut = 32 - ((h * 344 + within) % 32);
        const HVX_Vector packed_scales = hvx_vmem(p+256);
        const HVX_Vector scale_a = Q6_V_lo_W(Q6_W_vshuff_VVR(packed_scales, packed_scales, -2));
        const HVX_Vector rotated_scales = Q6_V_vror_VR(packed_scales, 64);
        const HVX_Vector scale_b = s->weight_type == HTP_TYPE_ARQ2_SPLIT
            ? Q6_V_lo_W(Q6_W_vshuff_VVR(rotated_scales, rotated_scales, -2)) : scale_a;
        __fp16 *out = s->dst + (size_t)t * 1024;
        for (unsigned half = 0; half < 2; ++half) {
            const HVX_Vector codes = hvx_vmem(p + 128 * half);
            const HVX_Vector v0 = Q6_V_vand_VV(codes, mask);
            const HVX_Vector v1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(codes,2),mask);
            const HVX_Vector v2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(codes,4),mask);
            const HVX_Vector v3 = Q6_Vub_vlsr_VubR(codes,6);
            const HVX_VectorPair p01=Q6_W_vshuff_VVR(v1,v0,-1), p23=Q6_W_vshuff_VVR(v3,v2,-1);
            const HVX_VectorPair cp01=Q6_W_vshuff_VVR(Q6_V_lo_W(p23),Q6_V_lo_W(p01),-64);
            const HVX_VectorPair cp23=Q6_W_vshuff_VVR(Q6_V_hi_W(p23),Q6_V_hi_W(p01),-64);
            const HVX_Vector values[4]={Q6_V_lo_W(cp01),Q6_V_hi_W(cp01),Q6_V_lo_W(cp23),Q6_V_hi_W(cp23)};
            for (unsigned part=0; part<4; ++part) {
                const HVX_VectorPair unpacked=Q6_Wh_vunpack_Vb(values[part]);
                for (unsigned pair=0; pair<2; ++pair) {
                    const unsigned local_k=half*16+part*4+pair*2;
                    const HVX_Vector cv=pair ? Q6_V_hi_W(unpacked) : Q6_V_lo_W(unpacked);
                    const HVX_Vector sv=local_k < cut ? scale_a : scale_b;
                    hvx_vmem(out+half*512+128*part+64*pair)=arq2_scale_codes(sv,cv);
                }
            }
        }
    }
}
