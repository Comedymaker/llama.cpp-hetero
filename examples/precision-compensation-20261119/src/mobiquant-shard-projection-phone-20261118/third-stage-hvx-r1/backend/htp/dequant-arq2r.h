#include "arq2r-layout.h"
// Exact endpoint b=(q*s).half; b+(abs(s)/2)*(c1-1.5), then
// +(abs(s)/4)*(c2-1.5), rounded once to half. Stage0 uses exact bit operations.
static inline uint16_t arq2r_endpoint(uint16_t scale,unsigned b,unsigned c1,unsigned c2,unsigned stage) {
    const unsigned mag=scale&0x7fff, es=mag>>10, frac=mag&1023;
    const int q=(int)b-2, neg=(scale>>15)!=0;
    // The checkpoint explicitly masks increments to positive zero when the
    // scale is zero. Adding that to the rounded base produces positive zero.
    if (!mag) return 0;
    // Base must be rounded to FP16 first. Its overflow remains infinite.
    if (q==-2 && mag>=0x7800) return (uint16_t)((neg?0:0x8000)|0x7c00);
    uint64_t units=es?((uint64_t)(1024+frac)<<(es-1)):frac;
    int coeff=8*(neg?-q:q)+4*(int)c1-6;
    if (stage==2) coeff+=2*(int)c2-3;
    int64_t signed_value=(int64_t)units*coeff;
    const unsigned sign=signed_value<0 ? 0x8000u : 0;
    uint64_t value=(uint64_t)(signed_value<0?-signed_value:signed_value);
    unsigned len=0; for (uint64_t t=value;t;t>>=1) ++len;
    unsigned shift=len>14?len-11:3;
    uint64_t mant=value>>shift, rem=value&(((uint64_t)1<<shift)-1), half=(uint64_t)1<<(shift-1);
    if (rem>half || (rem==half && (mant&1))) ++mant;
    if (mant>=2048) { mant>>=1; ++shift; }
    if (shift==3 && mant<1024) return (uint16_t)(sign|mant);
    const unsigned exp=shift-2;
    if (exp>=31) return (uint16_t)(sign|0x7c00);
    return (uint16_t)(sign|(exp<<10)|(mant-1024));
}
static inline bool arq2r_fast_scales(HVX_Vector scale) {
    HVX_Vector exp=Q6_V_vand_VV(scale,Q6_Vh_vsplat_R(0x7c00));
    HVX_VectorPred low=Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(4<<10),exp);
    HVX_VectorPred high=Q6_Q_vcmp_gt_VhVh(exp,Q6_Vh_vsplat_R(24<<10));
    HVX_Vector bad=Q6_V_vmux_QVV(Q6_Q_or_QQ(low,high),Q6_V_vsplat_R(-1),Q6_V_vsplat_R(0));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,64)); bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,32));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,16)); bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,8));
    bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,4));
    uint32_t lanes[32] __attribute__((aligned(128))); hvx_vmem(lanes)=bad; return !lanes[0];
}
typedef struct { HVX_Vector v[4]; } arq2r_quad;
static inline arq2r_quad arq2r_unpack(const uint8_t *p,unsigned half) {
    const HVX_Vector x=hvx_vmem(p+128*half), mask=Q6_Vb_vsplat_R(3);
    const HVX_Vector a=Q6_V_vand_VV(x,mask), b=Q6_V_vand_VV(Q6_Vub_vlsr_VubR(x,2),mask);
    const HVX_Vector c=Q6_V_vand_VV(Q6_Vub_vlsr_VubR(x,4),mask), d=Q6_Vub_vlsr_VubR(x,6);
    const HVX_VectorPair ab=Q6_W_vshuff_VVR(b,a,-1),cd=Q6_W_vshuff_VVR(d,c,-1);
    const HVX_VectorPair lo=Q6_W_vshuff_VVR(Q6_V_lo_W(cd),Q6_V_lo_W(ab),-64);
    const HVX_VectorPair hi=Q6_W_vshuff_VVR(Q6_V_hi_W(cd),Q6_V_hi_W(ab),-64);
    arq2r_quad result={{Q6_V_lo_W(lo),Q6_V_hi_W(lo),Q6_V_lo_W(hi),Q6_V_hi_W(hi)}}; return result;
}
static inline HVX_Vector arq2r_product(HVX_Vector scale,HVX_Vector base,HVX_Vector c1,HVX_Vector c2,
                                        unsigned stage,bool fast) {
    if (fast) {
        HVX_Vector q=Q6_Vh_vsub_VhVh(base,Q6_Vh_vsplat_R(2));
        q=Q6_Vh_vasl_VhR(q,3);
        const HVX_Vector neg=Q6_Vh_vasr_VhR(scale,15);
        q=Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(q,neg),neg);
        q=Q6_Vh_vadd_VhVh(q,Q6_Vh_vsub_VhVh(Q6_Vh_vasl_VhR(c1,2),Q6_Vh_vsplat_R(6)));
        if (stage==2) q=Q6_Vh_vadd_VhVh(q,Q6_Vh_vsub_VhVh(Q6_Vh_vasl_VhR(c2,1),Q6_Vh_vsplat_R(3)));
        const HVX_Vector abs=Q6_V_vand_VV(scale,Q6_Vh_vsplat_R(0x7fff));
        const HVX_Vector d=Q6_Vh_vsub_VhVh(abs,Q6_Vh_vsplat_R(3<<10));
        return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(q),d));
    }
    uint16_t sc[64] __attribute__((aligned(128))),bc[64] __attribute__((aligned(128)));
    uint16_t x1[64] __attribute__((aligned(128))),x2[64] __attribute__((aligned(128)));
    uint16_t out[64] __attribute__((aligned(128)));
    hvx_vmem(sc)=scale; hvx_vmem(bc)=base; hvx_vmem(x1)=c1; hvx_vmem(x2)=c2;
    for (unsigned i=0;i<64;++i) out[i]=arq2r_endpoint(sc[i],bc[i],x1[i],x2[i],stage);
    return hvx_vmem(out);
}
// Each byte is one independent 2-bit code, already in HMX order. Combine
// the three planes before the single signed byte-to-halfword unpack.
static inline __attribute__((always_inline)) HVX_Vector arq2r_byte_coeff(HVX_Vector base,HVX_Vector c1,HVX_Vector c2,
                                          HVX_Vector signs,unsigned stage) {
    HVX_Vector q=Q6_Vb_vsub_VbVb(base,Q6_Vb_vsplat_R(2));
    q=Q6_Vb_vadd_VbVb(q,q); q=Q6_Vb_vadd_VbVb(q,q); q=Q6_Vb_vadd_VbVb(q,q);
    q=Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q,signs),signs);
    HVX_Vector r=Q6_Vb_vadd_VbVb(c1,c1); r=Q6_Vb_vadd_VbVb(r,r);
    q=Q6_Vb_vadd_VbVb(q,Q6_Vb_vsub_VbVb(r,Q6_Vb_vsplat_R(6)));
    if(stage==2) q=Q6_Vb_vadd_VbVb(q,Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(c2,c2),Q6_Vb_vsplat_R(3)));
    return q;
}
static inline HVX_Vector arq2r_byte_signs(HVX_Vector scale) {
    const HVX_Vector signs=Q6_Vh_vasr_VhR(scale,15);
    return Q6_Vb_vpack_VhVh_sat(signs,signs);
}
static inline HVX_Vector arq2r_native_coeff(HVX_Vector scale,HVX_Vector coeff) {
    const HVX_Vector mag=Q6_V_vand_VV(scale,Q6_Vh_vsplat_R(0x7fff));
    const HVX_Vector d=Q6_Vh_vsub_VhVh(mag,Q6_Vh_vsplat_R(3<<10));
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(coeff),d));
}
static inline HVX_Vector arq2r_native_prepared(HVX_Vector native_scale,HVX_Vector coeff) {
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(coeff),native_scale));
}
// Dedicated stage-zero path preserves signed zero, subnormals and overflow;
// it never touches stale residual plane bytes.
static inline void arq2r_stage0(const uint8_t *p,__fp16 *out,HVX_Vector a,HVX_Vector b,
                                 HVX_Vector valid,unsigned valid_k,unsigned cut) {
    for(unsigned half=0;half<2;++half) {
        const arq2r_quad q=arq2r_unpack(p+ARQ2R_BASE_OFFSET,half);
        for(unsigned part=0;part<4;++part) {
            const unsigned k=half*16+part*4;
            if(k>=valid_k) {
                hvx_vmem(out+half*512+part*128)=Q6_V_vsplat_R(0);
                hvx_vmem(out+half*512+part*128+64)=Q6_V_vsplat_R(0); continue;
            }
            const HVX_VectorPair v=Q6_Wh_vunpack_Vb(q.v[part]);
            const HVX_Vector scale=k<cut?a:b;
            hvx_vmem(out+half*512+part*128)=Q6_V_vand_VV(arq2_scale_codes(scale,Q6_V_lo_W(v)),valid);
            hvx_vmem(out+half*512+part*128+64)=Q6_V_vand_VV(arq2_scale_codes(scale,Q6_V_hi_W(v)),valid);
        }
    }
}
static inline __attribute__((always_inline)) void arq2r_selected(const uint8_t *p,__fp16 *out,HVX_Vector a,HVX_Vector b,
        HVX_Vector sa,HVX_Vector sb,HVX_Vector da,HVX_Vector db,
        HVX_Vector valid,unsigned valid_k,unsigned cut,unsigned stage,bool af,bool bf) {
    for(unsigned half=0;half<2;++half) {
        const arq2r_quad q=arq2r_unpack(p+ARQ2R_BASE_OFFSET,half);
        const arq2r_quad q1=arq2r_unpack(p+ARQ2R_STAGE1_OFFSET,half);
        arq2r_quad q2; if(stage==2)q2=arq2r_unpack(p+ARQ2R_STAGE2_OFFSET,half);
        for(unsigned part=0;part<4;++part) {
            const unsigned k=half*16+part*4;
            if(k>=valid_k) {
                hvx_vmem(out+half*512+part*128)=Q6_V_vsplat_R(0);
                hvx_vmem(out+half*512+part*128+64)=Q6_V_vsplat_R(0); continue;
            }
            const HVX_Vector scale=k<cut?a:b; const bool fast=k<cut?af:bf;
            HVX_Vector lo,hi;
            if(fast) {
                const HVX_Vector coeff=arq2r_byte_coeff(q.v[part],q1.v[part],
                    stage==2?q2.v[part]:Q6_V_vsplat_R(0),k<cut?sa:sb,stage);
                const HVX_VectorPair v=Q6_Wh_vunpack_Vb(coeff);
                const HVX_Vector native_scale=k<cut?da:db;
                lo=arq2r_native_prepared(native_scale,Q6_V_lo_W(v)); hi=arq2r_native_prepared(native_scale,Q6_V_hi_W(v));
            } else {
                const HVX_VectorPair v=Q6_Wh_vunpack_Vb(q.v[part]),v1=Q6_Wh_vunpack_Vb(q1.v[part]);
                const HVX_VectorPair v2=stage==2?Q6_Wh_vunpack_Vb(q2.v[part]):Q6_W_vcombine_VV(Q6_V_vsplat_R(0),Q6_V_vsplat_R(0));
                lo=arq2r_product(scale,Q6_V_lo_W(v),Q6_V_lo_W(v1),Q6_V_lo_W(v2),stage,false);
                hi=arq2r_product(scale,Q6_V_hi_W(v),Q6_V_hi_W(v1),Q6_V_hi_W(v2),stage,false);
            }
            hvx_vmem(out+half*512+part*128)=Q6_V_vand_VV(lo,valid);
            hvx_vmem(out+half*512+part*128+64)=Q6_V_vand_VV(hi,valid);
        }
    }
}
// Full tiles use one scale bank and no row/tail masks. These helpers use
// exactly the byte coefficient and FP16 product operations of the generic path.
static inline __attribute__((always_inline)) void arq2r_stage0_full(
        const uint8_t *p, __fp16 *out, HVX_Vector scale) {
    for (unsigned half=0;half<2;++half) {
        const arq2r_quad q=arq2r_unpack(p+ARQ2R_BASE_OFFSET,half);
        for (unsigned part=0;part<4;++part) {
            const HVX_VectorPair unpack=Q6_Wh_vunpack_Vb(q.v[part]);
            hvx_vmem(out+half*512+part*128)=arq2_scale_codes(scale,Q6_V_lo_W(unpack));
            hvx_vmem(out+half*512+part*128+64)=arq2_scale_codes(scale,Q6_V_hi_W(unpack));
        }
    }
}
static inline __attribute__((always_inline)) void arq2r_selected_full(
        const uint8_t *p, __fp16 *out, HVX_Vector scale, const unsigned stage) {
    const HVX_Vector signs=arq2r_byte_signs(scale);
    const HVX_Vector native_scale=Q6_Vh_vsub_VhVh(Q6_V_vand_VV(scale,Q6_Vh_vsplat_R(0x7fff)),
                                                 Q6_Vh_vsplat_R(3<<10));
    for (unsigned half=0;half<2;++half) {
        const arq2r_quad q=arq2r_unpack(p+ARQ2R_BASE_OFFSET,half);
        const arq2r_quad q1=arq2r_unpack(p+ARQ2R_STAGE1_OFFSET,half);
        arq2r_quad q2;
        if(stage==2) q2=arq2r_unpack(p+ARQ2R_STAGE2_OFFSET,half);
        for (unsigned part=0;part<4;++part) {
            const HVX_Vector c=arq2r_byte_coeff(q.v[part],q1.v[part],
                stage==2?q2.v[part]:Q6_V_vsplat_R(0),signs,stage);
            const HVX_VectorPair unpack=Q6_Wh_vunpack_Vb(c);
            hvx_vmem(out+half*512+part*128)=arq2r_native_prepared(native_scale,Q6_V_lo_W(unpack));
            hvx_vmem(out+half*512+part*128+64)=arq2r_native_prepared(native_scale,Q6_V_hi_W(unpack));
        }
    }
}
// Third-stage tiles use an exact integer endpoint and one final half rounding.
// The old 0/1/2 paths below are intentionally unchanged.
static uint16_t arq2r_endpoint3(uint16_t scale,unsigned b,unsigned c1,unsigned c2,unsigned c3,unsigned mask) {
    const unsigned mag=scale&0x7fff, es=mag>>10, frac=mag&1023;
    const int q=(int)b-2, neg=(scale>>15)!=0;
    if (!mag) return 0;
    if (q==-2 && mag>=0x7800) return (uint16_t)((neg?0:0x8000)|0x7c00);
    const uint64_t units=es?((uint64_t)(1024+frac)<<(es-1)):frac;
    int coeff=16*(neg?-q:q);
    if(mask&1) coeff+=8*(int)c1-12;
    if(mask&2) coeff+=4*(int)c2-6;
    if(mask&4) coeff+=2*(int)c3-3;
    const int64_t value_signed=(int64_t)units*coeff;
    const unsigned sign=value_signed<0?0x8000u:0;
    const uint64_t value=(uint64_t)(value_signed<0?-value_signed:value_signed);
    unsigned len=0; for(uint64_t v=value;v;v>>=1) ++len;
    unsigned shift=len>15?len-11:4;
    uint64_t mant=value>>shift,rem=value&(((uint64_t)1<<shift)-1),half=(uint64_t)1<<(shift-1);
    if(rem>half || (rem==half && (mant&1))) ++mant;
    if(mant>=2048){mant>>=1;++shift;}
    if(shift==4 && mant<1024)return (uint16_t)(sign|mant);
    const unsigned exp=shift-3;
    if(exp>=31)return (uint16_t)(sign|0x7c00);
    return (uint16_t)(sign|(exp<<10)|(mant-1024));
}
static void arq2r_stage3_scalar(const uint8_t *p,__fp16 *out,unsigned mask,
                                unsigned valid_r,unsigned valid_k,unsigned cut) {
    uint16_t *dst=(uint16_t *)out;
    for(unsigned k=0;k<32;++k) for(unsigned r=0;r<32;++r) {
        const unsigned pos=(k/2)*64+r*2+k%2;
        if(k>=valid_k || r>=valid_r){dst[pos]=0;continue;}
        const unsigned idx=(k/4)*32+r,shift=(k%4)*2;
        const unsigned b=(p[ARQ2R_BASE_OFFSET+idx]>>shift)&3u;
        const unsigned c1=mask&1?(p[ARQ2R_STAGE1_OFFSET+idx]>>shift)&3u:0;
        const unsigned c2=mask&2?(p[ARQ2R_STAGE2_OFFSET+idx]>>shift)&3u:0;
        const unsigned c3=(p[ARQ2R_STAGE3_OFFSET+idx]>>shift)&3u;
        const uint16_t scale=((const uint16_t *)(p+(k<cut?ARQ2R_SCALE_A_OFFSET:ARQ2R_SCALE_B_OFFSET)))[r];
        dst[pos]=arq2r_endpoint3(scale,b,c1,c2,c3,mask);
    }
}

#include "dequant-arq2r-stage3-hvx.h"

static void dequantize_tiled_weight_to_fp16_task_arq2r(
        const tiled_dequantize_state_t *s,uint32_t first,uint32_t last) {
    for(uint32_t t=first;t<last;++t) {
        const uint8_t *p=s->src+(size_t)t*s->aligned_tile_size;
        const unsigned stage=p[ARQ2R_META_OFFSET],valid_r=p[ARQ2R_META_OFFSET+1];
        const unsigned valid_k=p[ARQ2R_META_OFFSET+2],cut=p[ARQ2R_META_OFFSET+3];
        if(stage>=20u) { if (!arq2r_stage3_hvx(p,s->dst+(size_t)t*1024,stage&7u,valid_r,valid_k,cut)) arq2r_stage3_scalar(p,s->dst+(size_t)t*1024,stage&7u,valid_r,valid_k,cut); continue; }
        const HVX_Vector packed=hvx_vmem(p+ARQ2R_SCALE_A_OFFSET),rot=Q6_V_vror_VR(packed,64);
        const HVX_Vector a_raw=Q6_V_lo_W(Q6_W_vshuff_VVR(packed,packed,-2));
        if(valid_r==32 && valid_k==32 && cut==32) {
            __fp16 *out=s->dst+(size_t)t*1024;
            if(stage==0) { arq2r_stage0_full(p,out,a_raw); continue; }
            if(arq2r_fast_scales(a_raw)) {
                if(stage==1) arq2r_selected_full(p,out,a_raw,1);
                else arq2r_selected_full(p,out,a_raw,2);
                continue;
            }
        }
        const HVX_Vector b_raw=cut==32?a_raw:Q6_V_lo_W(Q6_W_vshuff_VVR(rot,rot,-2));
        const HVX_VectorPred rows=Q6_Q_vsetq_R(valid_r*4);
        const HVX_Vector valid=valid_r==32?Q6_V_vsplat_R(-1):Q6_V_vmux_QVV(rows,Q6_V_vsplat_R(-1),Q6_V_vsplat_R(0));
        __fp16 *out=s->dst+(size_t)t*1024;
        if(stage==0) { arq2r_stage0(p,out,a_raw,b_raw,valid,valid_k,cut); continue; }
        const HVX_Vector a=valid_r==32?a_raw:Q6_V_vmux_QVV(rows,a_raw,Q6_Vh_vsplat_R(0x1000));
        const HVX_Vector b=valid_r==32?b_raw:Q6_V_vmux_QVV(rows,b_raw,Q6_Vh_vsplat_R(0x1000));
        const bool af=arq2r_fast_scales(a),bf=cut==32?af:arq2r_fast_scales(b);
        const HVX_Vector sa=arq2r_byte_signs(a),sb=cut==32?sa:arq2r_byte_signs(b);
        const HVX_Vector zero=Q6_V_vsplat_R(0),magmask=Q6_Vh_vsplat_R(0x7fff),div8=Q6_Vh_vsplat_R(3<<10);
        // Never pass a transformed exceptional scale to the fallback path.
        const HVX_Vector da=af?Q6_Vh_vsub_VhVh(Q6_V_vand_VV(a,magmask),div8):zero;
        const HVX_Vector db=cut==32?da:(bf?Q6_Vh_vsub_VhVh(Q6_V_vand_VV(b,magmask),div8):zero);
        if(stage==1) arq2r_selected(p,out,a,b,sa,sb,da,db,valid,valid_k,cut,1,af,bf);
        else arq2r_selected(p,out,a,b,sa,sb,da,db,valid,valid_k,cut,2,af,bf);
    }
}
