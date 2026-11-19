// Stage 3: exactly representable FP32 product, followed by one FP16 rounding.
// The integer coefficient is odd and bounded by 53, hence its product with
// the 11-bit FP16 significand has at most 17 significant bits. Restricting
// scale exponents to [5,24] makes scale/16 exact and normal, and prevents
// both FP16 result overflow and base (-2*scale) overflow.
static inline bool arq2r_stage3_safe(HVX_Vector scale) {
    HVX_Vector exp=Q6_V_vand_VV(scale,Q6_Vh_vsplat_R(0x7c00));
    HVX_VectorPred low=Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(5<<10),exp);
    HVX_VectorPred high=Q6_Q_vcmp_gt_VhVh(exp,Q6_Vh_vsplat_R(24<<10));
    HVX_Vector bad=Q6_V_vmux_QVV(Q6_Q_or_QQ(low,high),Q6_V_vsplat_R(-1),Q6_V_vsplat_R(0));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,64)); bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,32));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,16)); bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,8));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,4));
    uint32_t lanes[32] __attribute__((aligned(128))); hvx_vmem(lanes)=bad; return !lanes[0];
}
static inline HVX_Vector arq2r_stage3_mul(HVX_Vector coeff,HVX_Vector scale) {
    HVX_VectorPair p=Q6_Wsf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(coeff),scale);
    return Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(p),Q6_V_hi_W(p));
}
static bool arq2r_stage3_hvx(const uint8_t *p,__fp16 *out,unsigned mask,
                              unsigned valid_r,unsigned valid_k,unsigned cut) {
    if ((valid_k&3u) || (cut&3u) || valid_r>32 || valid_k>32 || cut>32 || !(mask&4)) return false;
    const HVX_Vector packed=hvx_vmem(p+ARQ2R_SCALE_A_OFFSET),rot=Q6_V_vror_VR(packed,64);
    const HVX_Vector a=Q6_V_lo_W(Q6_W_vshuff_VVR(packed,packed,-2));
    const HVX_Vector b=cut==32?a:Q6_V_lo_W(Q6_W_vshuff_VVR(rot,rot,-2));
    if (!arq2r_stage3_safe(a) || (cut<valid_k && !arq2r_stage3_safe(b))) return false;
    const HVX_Vector sa=arq2r_byte_signs(a),sb=cut==32?sa:arq2r_byte_signs(b);
    const HVX_Vector mag=Q6_Vh_vsplat_R(0x7fff),div=Q6_Vh_vsplat_R(4<<10);
    const HVX_Vector da=Q6_Vh_vsub_VhVh(Q6_V_vand_VV(a,mag),div);
    const HVX_Vector db=cut==32?da:Q6_Vh_vsub_VhVh(Q6_V_vand_VV(b,mag),div);
    const HVX_VectorPred rows=Q6_Q_vsetq_R(valid_r*4);
    const HVX_Vector valid=valid_r==32?Q6_V_vsplat_R(-1):Q6_V_vmux_QVV(rows,Q6_V_vsplat_R(-1),Q6_V_vsplat_R(0));
    for(unsigned half=0;half<2;++half) {
        const arq2r_quad q=arq2r_unpack(p+ARQ2R_BASE_OFFSET,half);
        arq2r_quad q1,q2;
        if(mask&1) q1=arq2r_unpack(p+ARQ2R_STAGE1_OFFSET,half);
        if(mask&2) q2=arq2r_unpack(p+ARQ2R_STAGE2_OFFSET,half);
        const arq2r_quad q3=arq2r_unpack(p+ARQ2R_STAGE3_OFFSET,half);
        for(unsigned part=0;part<4;++part) {
            const unsigned k=half*16+part*4;
            if(k>=valid_k) { hvx_vmem(out+half*512+part*128)=Q6_V_vsplat_R(0); hvx_vmem(out+half*512+part*128+64)=Q6_V_vsplat_R(0); continue; }
            HVX_Vector c=Q6_Vb_vsub_VbVb(q.v[part],Q6_Vb_vsplat_R(2));
            c=Q6_Vb_vadd_VbVb(c,c); c=Q6_Vb_vadd_VbVb(c,c); c=Q6_Vb_vadd_VbVb(c,c); c=Q6_Vb_vadd_VbVb(c,c);
            const HVX_Vector sign=k<cut?sa:sb;
            c=Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(c,sign),sign);
            if(mask&1) { HVX_Vector x=Q6_Vb_vadd_VbVb(q1.v[part],q1.v[part]); x=Q6_Vb_vadd_VbVb(x,x); x=Q6_Vb_vadd_VbVb(x,x); c=Q6_Vb_vadd_VbVb(c,Q6_Vb_vsub_VbVb(x,Q6_Vb_vsplat_R(12))); }
            if(mask&2) { HVX_Vector x=Q6_Vb_vadd_VbVb(q2.v[part],q2.v[part]); x=Q6_Vb_vadd_VbVb(x,x); c=Q6_Vb_vadd_VbVb(c,Q6_Vb_vsub_VbVb(x,Q6_Vb_vsplat_R(6))); }
            c=Q6_Vb_vadd_VbVb(c,Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(q3.v[part],q3.v[part]),Q6_Vb_vsplat_R(3)));
            const HVX_VectorPair v=Q6_Wh_vunpack_Vb(c); const HVX_Vector d=k<cut?da:db;
            hvx_vmem(out+half*512+part*128)=Q6_V_vand_VV(arq2r_stage3_mul(Q6_V_lo_W(v),d),valid);
            hvx_vmem(out+half*512+part*128+64)=Q6_V_vand_VV(arq2r_stage3_mul(Q6_V_hi_W(v),d),valid);
        }
    }
    return true;
}
