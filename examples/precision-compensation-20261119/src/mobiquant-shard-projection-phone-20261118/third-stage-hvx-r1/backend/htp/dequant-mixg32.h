// The arguments below are literal plane and lane indices. Each expanded
// intrinsic therefore sees constant shifts; no plane/lane loop remains on the
// staged Q2, Q3, or compensated Q4 paths.
#define MIXG32_PLANE(P, J) \
    Q6_V_vor_VV( \
        Q6_Vh_vasl_VhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(planes[P], 2 * (J)), mask1), (P)), \
        Q6_Vh_vasl_VhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(planes[P], 2 * (J)), mask2), (P) + 3))
#define MIXG32_BUILD_2(J) \
    (out[J] = Q6_V_vor_VV(MIXG32_PLANE(2, J), MIXG32_PLANE(3, J)))
#define MIXG32_BUILD_3(J) \
    (out[J] = Q6_V_vor_VV(MIXG32_PLANE(1, J), \
                          Q6_V_vor_VV(MIXG32_PLANE(2, J), MIXG32_PLANE(3, J))))
#define MIXG32_BUILD_4(J) \
    (out[J] = Q6_V_vor_VV(Q6_V_vor_VV(MIXG32_PLANE(0, J), MIXG32_PLANE(1, J)), \
                          Q6_V_vor_VV(MIXG32_PLANE(2, J), MIXG32_PLANE(3, J))))

// Exact integer product of a binary16 scale and a small integer, rounded once
// to binary16, ties to even. Units are 2^-24, including subnormal scales.
static inline uint16_t mixg32_residual_product(uint16_t h, int coeff) {
    unsigned sign = (h >> 15) ^ (coeff < 0);
    unsigned exp = (h >> 10) & 31u, frac = h & 1023u;
    unsigned mag = coeff < 0 ? (unsigned)-coeff : (unsigned)coeff;
    if (exp == 31u) return (uint16_t)((sign << 15) | 0x7c00u | (frac ? 0x0200u : 0));
    uint64_t v = (uint64_t)(exp ? 1024u + frac : frac) * mag;
    if (exp) v <<= exp - 1u;
    if (!v) return (uint16_t)(sign << 15);
    if (v < 1024u) return (uint16_t)((sign << 15) | v);
    unsigned top = 0; for (uint64_t x = v; x >>= 1;) ++top;
    unsigned shift = top - 10u;
    uint64_t m = v >> shift;
    if (shift) {
        const uint64_t rem = v & (((uint64_t)1 << shift) - 1u);
        const uint64_t half = (uint64_t)1 << (shift - 1u);
        if (rem > half || (rem == half && (m & 1u))) ++m;
    }
    if (m == 2048u) { m >>= 1; ++shift; }
    if (shift + 1u >= 31u) return (uint16_t)((sign << 15) | 0x7c00u);
    return (uint16_t)((sign << 15) | ((shift + 1u) << 10) | (m - 1024u));
}

// Normal finite FP32 products to binary16 RNE. The caller checks a
// conservative scale range guaranteeing every nonzero coefficient is normal
// and cannot overflow; residual coefficients are odd and never zero.
static inline HVX_Vector mixg32_normal_half_bits(HVX_Vector x) {
    HVX_Vector a = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector lsb = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a, 13), Q6_V_vsplat_R(1));
    HVX_Vector b = Q6_Vw_vadd_VwVw(a, Q6_Vw_vadd_VwVw(lsb, Q6_V_vsplat_R(0xfff)));
    b = Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(b, 13), Q6_V_vsplat_R(0x1c000));
    HVX_Vector sign = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(x, 16), Q6_V_vsplat_R(0x8000));
    HVX_Vector normal = Q6_V_vor_VV(Q6_V_vand_VV(b, Q6_V_vsplat_R(0x7fff)), sign);
    // Padding carries signed zero scales. Preserve the product's signed zero
    // without routing the other 1023 weights through scalar exact conversion.
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(a, Q6_V_vsplat_R(0)), sign, normal);
}
// Private divisor-2 build: values=4*qhigh2+rp-8; coefficient=4*qhigh2+2*rp-11.
static inline HVX_Vector mixg32_residual_coeff(HVX_Vector values) {
    return Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(values, Q6_V_vand_VV(values, Q6_Vh_vsplat_R(3))), Q6_Vh_vsplat_R(3));
}
static inline HVX_Vector mixg32_normal_product(HVX_Vector values, HVX_Vector scales) {
    HVX_Vector coeff = mixg32_residual_coeff(values);
    HVX_VectorPair p = Q6_Wsf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(coeff), scales);
    return Q6_V_vor_VV(mixg32_normal_half_bits(Q6_V_lo_W(p)),
                        Q6_Vw_vasl_VwR(mixg32_normal_half_bits(Q6_V_hi_W(p)), 16));
}

// DSP exhaustive check: all finite normal scales and signed zeros agree with
// exact binary16 RNE for the 16 supported coefficients. Nonzero subnormals
// differ and MUST retain the exact fallback below.
#ifndef Q24_RESIDUAL_NATIVE_PRODUCT
#define Q24_RESIDUAL_NATIVE_PRODUCT 1
#endif
static inline HVX_Vector mixg32_native_product(HVX_Vector values, HVX_Vector scales) {
    HVX_Vector coeff = mixg32_residual_coeff(values);
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(coeff), scales));
}

// Match the original scalar test exactly: reject subnormals and exponents
// above 25, while accepting signed zero. Reduce the lane mask by OR.
static inline bool mixg32_scales_normal(HVX_Vector scales) {
    HVX_Vector abs = Q6_V_vand_VV(scales, Q6_Vh_vsplat_R(0x7fff));
    HVX_Vector exp = Q6_V_vand_VV(abs, Q6_Vh_vsplat_R(0x7c00));
    HVX_Vector zero = Q6_Vh_vsplat_R(0);
    HVX_VectorPred sub = Q6_Q_and_QQ(Q6_Q_vcmp_eq_VhVh(exp, zero),
                                      Q6_Q_not_Q(Q6_Q_vcmp_eq_VhVh(abs, zero)));
    HVX_VectorPred high = Q6_Q_vcmp_gt_VhVh(exp, Q6_Vh_vsplat_R(25 << 10));
    HVX_Vector bad = Q6_V_vmux_QVV(Q6_Q_or_QQ(sub, high), Q6_V_vsplat_R(-1), zero);
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
    uint32_t reduced[32] __attribute__((aligned(128)));
    hvx_vmem(reduced) = bad;
    return reduced[0] == 0;
}

#define Q24_DIAGNOSTIC_NATIVE 0
#if Q24_DIAGNOSTIC_NATIVE
#include "/task/native-r3/native-selftest.h"
#endif
// Fuse plane reconstruction with the original Q4_0 conversion.
// Byte 578 == 1 denotes four planes and scales already staged in VTCM.
static void dequantize_tiled_weight_to_fp16_task_mix_g32(
        const tiled_dequantize_state_t *state, uint32_t start_tile, uint32_t end_tile) {
#if Q24_DIAGNOSTIC_NATIVE
    static volatile int native_test_started = 0;
    if (__sync_bool_compare_and_swap(&native_test_started, 0, 1)) q24_native_selftest();
#endif
    const HVX_Vector mask1 = Q6_Vb_vsplat_R(1);
    const HVX_Vector mask2 = Q6_Vb_vsplat_R(2);
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector i8 = Q6_Vb_vsplat_R(8);
    for (uint32_t t = start_tile; t < end_tile; ++t) {
        const uint8_t *inc = state->src + (size_t)t * HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_Q4_0;
        __fp16 *dst_ptr = state->dst + (size_t)t * HTP_MM_HMX_TILE_N_ELMS;
        HVX_Vector planes[4], out[4], v_sc;
        // Test the staging discriminator first: metadata 579 and 577 may be
        // stale when this is a legacy residual tile.
        if (inc[578] == 1) {
            v_sc = hvx_vmem(inc + 512);
            if (inc[579] == 1 && inc[577] == 2) {
                planes[2] = hvx_vmem(inc + 256);
                planes[3] = hvx_vmem(inc + 384);
                MIXG32_BUILD_2(0); MIXG32_BUILD_2(1);
                MIXG32_BUILD_2(2); MIXG32_BUILD_2(3);
            } else if (inc[579] == 1 && inc[577] == 3) {
                planes[1] = hvx_vmem(inc + 128);
                planes[2] = hvx_vmem(inc + 256);
                planes[3] = hvx_vmem(inc + 384);
                MIXG32_BUILD_3(0); MIXG32_BUILD_3(1);
                MIXG32_BUILD_3(2); MIXG32_BUILD_3(3);
            } else if (inc[579] != 1) {
                planes[0] = hvx_vmem(inc);
                planes[1] = hvx_vmem(inc + 128);
                planes[2] = hvx_vmem(inc + 256);
                planes[3] = hvx_vmem(inc + 384);
                MIXG32_BUILD_4(0); MIXG32_BUILD_4(1);
                MIXG32_BUILD_4(2); MIXG32_BUILD_4(3);
            } else {
                // Preserve the original behavior for other base-only widths.
                const unsigned first_plane = 4 - inc[577];
                for (unsigned p = first_plane; p < 4; ++p)
                    planes[p] = hvx_vmem(inc + p * 128);
                for (unsigned j = 0; j < 4; ++j) {
                    HVX_Vector v = Q6_Vb_vsplat_R(0);
                    for (unsigned p = first_plane; p < 4; ++p) {
                        HVX_Vector x = Q6_Vub_vlsr_VubR(planes[p], 2 * j);
                        HVX_Vector lo = Q6_Vh_vasl_VhR(Q6_V_vand_VV(x, mask1), p);
                        HVX_Vector hi = Q6_Vh_vasl_VhR(Q6_V_vand_VV(x, mask2), p + 3);
                        v = Q6_V_vor_VV(v, Q6_V_vor_VV(lo, hi));
                    }
                    out[j] = v;
                }
            }
        } else {
            uint32_t offset;
            memcpy(&offset, inc + 580, sizeof(offset));
            const unsigned bits = inc[577], low_bits = 4 - bits;
            const uint8_t *base = state->residual_payload + offset;
            for (unsigned p = 0; p < 4; ++p) {
                planes[p] = p < low_bits ? hvx_vmem(inc + p * 128) :
                                           hvx_vmemu(base + (p - low_bits) * 128);
            }
            // Only 64 scale bytes are guaranteed present on the final tile.
            uint8_t scale_buf[128] __attribute__((aligned(128))) = {0};
            memcpy(scale_buf, base + bits * 128, 64);
            v_sc = hvx_vmem(scale_buf);
            MIXG32_BUILD_4(0); MIXG32_BUILD_4(1);
            MIXG32_BUILD_4(2); MIXG32_BUILD_4(3);
        }
        HVX_Vector v_scale_duplicated = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
        HVX_VectorPair a = Q6_W_vshuff_VVR(out[1], out[0], -32);
        HVX_VectorPair b = Q6_W_vshuff_VVR(out[3], out[2], -32);
        HVX_VectorPair c = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -64);
        HVX_VectorPair d = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -64);
        HVX_Vector vq0 = Q6_V_lo_W(c);
        HVX_Vector vq1 = Q6_V_hi_W(c);
        HVX_Vector vq2 = Q6_V_lo_W(d);
        HVX_Vector vq3 = Q6_V_hi_W(d);
        // Nibble extraction
        HVX_Vector v_lo0 = Q6_V_vand_VV(vq0, mask_h4);
        HVX_Vector v_hi0 = Q6_Vub_vlsr_VubR(vq0, 4);
        HVX_Vector v_lo1 = Q6_V_vand_VV(vq1, mask_h4);
        HVX_Vector v_hi1 = Q6_Vub_vlsr_VubR(vq1, 4);
        HVX_Vector v_lo2 = Q6_V_vand_VV(vq2, mask_h4);
        HVX_Vector v_hi2 = Q6_Vub_vlsr_VubR(vq2, 4);
        HVX_Vector v_lo3 = Q6_V_vand_VV(vq3, mask_h4);
        HVX_Vector v_hi3 = Q6_Vub_vlsr_VubR(vq3, 4);

        // Offsetting (-8)
        v_lo0 = Q6_Vb_vsub_VbVb(v_lo0, i8);
        v_hi0 = Q6_Vb_vsub_VbVb(v_hi0, i8);
        v_lo1 = Q6_Vb_vsub_VbVb(v_lo1, i8);
        v_hi1 = Q6_Vb_vsub_VbVb(v_hi1, i8);
        v_lo2 = Q6_Vb_vsub_VbVb(v_lo2, i8);
        v_hi2 = Q6_Vb_vsub_VbVb(v_hi2, i8);
        v_lo3 = Q6_Vb_vsub_VbVb(v_lo3, i8);
        v_hi3 = Q6_Vb_vsub_VbVb(v_hi3, i8);

        // Shuffling
        HVX_VectorPair vp_shuf0 = Q6_W_vshuff_VVR(v_hi0, v_lo0, -1);
        HVX_VectorPair vp_shuf1 = Q6_W_vshuff_VVR(v_hi1, v_lo1, -1);
        HVX_VectorPair vp_shuf2 = Q6_W_vshuff_VVR(v_hi2, v_lo2, -1);
        HVX_VectorPair vp_shuf3 = Q6_W_vshuff_VVR(v_hi3, v_lo3, -1);

        // Unpack to 16-bit
        HVX_VectorPair vp_int16_lo0 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(vp_shuf0));
        HVX_VectorPair vp_int16_hi0 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(vp_shuf0));
        HVX_VectorPair vp_int16_lo1 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(vp_shuf1));
        HVX_VectorPair vp_int16_hi1 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(vp_shuf1));
        HVX_VectorPair vp_int16_lo2 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(vp_shuf2));
        HVX_VectorPair vp_int16_hi2 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(vp_shuf2));
        HVX_VectorPair vp_int16_lo3 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(vp_shuf3));
        HVX_VectorPair vp_int16_hi3 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(vp_shuf3));

        if (inc[578] == 1 && inc[579] == 2) {
            // Use the identical HMX plane shuffle above, then perform one exact
            // FP32-equivalent product and binary16 RNE, including subnormals.
            HVX_Vector vi[16] __attribute__((aligned(128))) = {
                Q6_V_lo_W(vp_int16_lo0), Q6_V_hi_W(vp_int16_lo0), Q6_V_lo_W(vp_int16_hi0), Q6_V_hi_W(vp_int16_hi0),
                Q6_V_lo_W(vp_int16_lo1), Q6_V_hi_W(vp_int16_lo1), Q6_V_lo_W(vp_int16_hi1), Q6_V_hi_W(vp_int16_hi1),
                Q6_V_lo_W(vp_int16_lo2), Q6_V_hi_W(vp_int16_lo2), Q6_V_lo_W(vp_int16_hi2), Q6_V_hi_W(vp_int16_hi2),
                Q6_V_lo_W(vp_int16_lo3), Q6_V_hi_W(vp_int16_lo3), Q6_V_lo_W(vp_int16_hi3), Q6_V_hi_W(vp_int16_hi3)
            };
            uint16_t scales[64] __attribute__((aligned(128)));
            bool normal = mixg32_scales_normal(v_scale_duplicated);
            if (normal) {
                for (unsigned i = 0; i < 16; ++i)
#if Q24_RESIDUAL_NATIVE_PRODUCT
                    hvx_vmem(dst_ptr + i * 64) = mixg32_native_product(vi[i], v_scale_duplicated);
#else
                    hvx_vmem(dst_ptr + i * 64) = mixg32_normal_product(vi[i], v_scale_duplicated);
#endif
            } else {
                hvx_vmem(scales) = v_scale_duplicated;
                const int16_t *values = (const int16_t *)vi;
                uint16_t *result = (uint16_t *)dst_ptr;
                for (unsigned i = 0; i < 1024; ++i)
                    result[i] = mixg32_residual_product(scales[i & 63u], values[i] + (values[i] & 3) - 3);
            }
            continue;
        }

        // Convert and scale multiplication
        HVX_Vector v_grp0_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_lo0)), v_scale_duplicated));
        HVX_Vector v_grp0_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_lo0)), v_scale_duplicated));
        HVX_Vector v_grp0_2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_hi0)), v_scale_duplicated));
        HVX_Vector v_grp0_3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_hi0)), v_scale_duplicated));

        HVX_Vector v_grp1_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_lo1)), v_scale_duplicated));
        HVX_Vector v_grp1_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_lo1)), v_scale_duplicated));
        HVX_Vector v_grp1_2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_hi1)), v_scale_duplicated));
        HVX_Vector v_grp1_3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_hi1)), v_scale_duplicated));

        HVX_Vector v_grp2_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_lo2)), v_scale_duplicated));
        HVX_Vector v_grp2_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_lo2)), v_scale_duplicated));
        HVX_Vector v_grp2_2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_hi2)), v_scale_duplicated));
        HVX_Vector v_grp2_3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_hi2)), v_scale_duplicated));

        HVX_Vector v_grp3_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_lo3)), v_scale_duplicated));
        HVX_Vector v_grp3_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_lo3)), v_scale_duplicated));
        HVX_Vector v_grp3_2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_int16_hi3)), v_scale_duplicated));
        HVX_Vector v_grp3_3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_int16_hi3)), v_scale_duplicated));

        hvx_vmem(dst_ptr +  0 * 64) = v_grp0_0;
        hvx_vmem(dst_ptr +  1 * 64) = v_grp0_1;
        hvx_vmem(dst_ptr +  2 * 64) = v_grp0_2;
        hvx_vmem(dst_ptr +  3 * 64) = v_grp0_3;

        hvx_vmem(dst_ptr +  4 * 64) = v_grp1_0;
        hvx_vmem(dst_ptr +  5 * 64) = v_grp1_1;
        hvx_vmem(dst_ptr +  6 * 64) = v_grp1_2;
        hvx_vmem(dst_ptr +  7 * 64) = v_grp1_3;

        hvx_vmem(dst_ptr +  8 * 64) = v_grp2_0;
        hvx_vmem(dst_ptr +  9 * 64) = v_grp2_1;
        hvx_vmem(dst_ptr + 10 * 64) = v_grp2_2;
        hvx_vmem(dst_ptr + 11 * 64) = v_grp2_3;

        hvx_vmem(dst_ptr + 12 * 64) = v_grp3_0;
        hvx_vmem(dst_ptr + 13 * 64) = v_grp3_1;
        hvx_vmem(dst_ptr + 14 * 64) = v_grp3_2;
        hvx_vmem(dst_ptr + 15 * 64) = v_grp3_3;
    }
}


#undef MIXG32_BUILD_4
#undef MIXG32_BUILD_3
#undef MIXG32_BUILD_2
#undef MIXG32_PLANE
