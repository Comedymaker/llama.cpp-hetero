// Diagnostic-only, host-readable exhaustive native FP16 product check.
// Counters: total, mismatches, first original scale bits, signed coefficient
// biased by 25, first actual half bits, first expected half bits.
static uint32_t gate35_native_test_counts[6];
#if GATE35_STAGE0_RETURN_TEST
// Compare direct signed-scale native product against the previous r12 native
// product for every finite normal scale in the guarded exponent range.
static void gate35_native_test_worker(unsigned int nth,unsigned int ith,void *data) {
    (void)nth; (void)data;
    if (ith) return;
    int16_t coeff[64] __attribute__((aligned(128)));
    uint16_t actual[64] __attribute__((aligned(128)));
    uint16_t expected[64] __attribute__((aligned(128)));
    for(unsigned i=0;i<64;++i) coeff[i]=(int16_t)((int)(i%4)-2);
    HVX_Vector v=hvx_vmem(coeff);
    HVX_Vector vtimes8=Q6_Vh_vasl_VhR(v,3);
    for (unsigned sign=0;sign<2;++sign) for(unsigned exp=4;exp<=24;++exp)
        for(unsigned frac=0;frac<1024;++frac) {
            uint16_t scale=(uint16_t)((sign<<15)|(exp<<10)|frac);
            uint16_t divided=(uint16_t)(((exp-3u)<<10)|frac);
#if GATE35_STAGE0_BITS
            HVX_Vector code=Q6_Vh_vadd_VhVh(v,Q6_Vh_vsplat_R(2));
            HVX_Vector r=gate35_stage0_lookup(code,Q6_Vh_vsplat_R(scale));
#else
            HVX_Vector r=Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v),Q6_Vh_vsplat_R(scale)));
            r=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(v,Q6_Vh_vsplat_R(0)),Q6_V_vsplat_R(0),r);
#endif
            hvx_vmem(actual)=r;
            HVX_Vector mask=Q6_Vh_vsplat_R(sign?-1:0);
            HVX_Vector oldcoeff=Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(vtimes8,mask),mask);
            HVX_Vector e=Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(oldcoeff),Q6_Vh_vsplat_R(divided)));
            hvx_vmem(expected)=e;
            for(unsigned i=0;i<4;++i) {
                ++gate35_native_test_counts[0];
                if(actual[i]!=expected[i]) {
                    if(!gate35_native_test_counts[1]) {
                        gate35_native_test_counts[2]=scale;
                        gate35_native_test_counts[3]=i;
                        gate35_native_test_counts[4]=actual[i];
                        gate35_native_test_counts[5]=expected[i];
                    }
                    ++gate35_native_test_counts[1];
                }
            }
        }
}
#elif GATE35_CHECK_RETURN_TEST
static void gate35_native_test_worker(unsigned int nth,unsigned int ith,void *data) {
    (void)nth; (void)data;
    if (ith) return;
    uint16_t scales[64] __attribute__((aligned(128)));
    for (unsigned valid=24;valid<=32;valid+=8)
        for(unsigned pos=0;pos<32;++pos)
            for(unsigned exp=0;exp<32;++exp)
                for(unsigned frac=0;frac<2;++frac) {
                    for(unsigned i=0;i<64;++i) scales[i]=(uint16_t)(10u<<10);
                    // Invalid N lanes and upper vector half deliberately contain
                    // exponents that must not influence the result.
                    for(unsigned i=valid;i<64;++i) scales[i]=0;
                    scales[pos]=(uint16_t)((exp<<10)|(frac?1023u:0u)|((pos&1u)<<15));
                    bool expected=pos>=valid || (exp>=4 && exp<=24);
                    bool got=gate35_vector_scales_normal((const uint8_t *)scales,valid);
                    ++gate35_native_test_counts[0];
                    if(got!=expected) {
                        if(!gate35_native_test_counts[1]) {
                            gate35_native_test_counts[2]=exp;
                            gate35_native_test_counts[3]=pos;
                            gate35_native_test_counts[4]=valid;
                            gate35_native_test_counts[5]=frac;
                        }
                        ++gate35_native_test_counts[1];
                    }
                }
}
#else
static void gate35_native_test_worker(unsigned int nth,unsigned int ith,void *data) {
    (void)nth; (void)data;
    if (ith) return;
    int16_t coeff[64] __attribute__((aligned(128)));
    uint16_t actual[64] __attribute__((aligned(128)));
    for (unsigned i=0;i<64;++i) coeff[i]=(int16_t)((int)(i%51)-25);
    HVX_Vector vcoeff=Q6_Vhf_equals_Vh(hvx_vmem(coeff));
    for (unsigned exp=4;exp<=24;++exp) for(unsigned frac=0;frac<1024;++frac) {
        uint16_t scale=(uint16_t)((exp<<10)|frac);
        uint16_t divided=(uint16_t)(scale-(3u<<10));
        HVX_Vector r=Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vcoeff,Q6_Vh_vsplat_R(divided)));
        hvx_vmem(actual)=r;
        for (unsigned i=0;i<51;++i) {
            const uint16_t expected=mixg32_residual_product(divided,coeff[i]);
            ++gate35_native_test_counts[0];
            if (actual[i]!=expected) {
                if (!gate35_native_test_counts[1]) {
                    gate35_native_test_counts[2]=scale;
                    gate35_native_test_counts[3]=(uint32_t)(coeff[i]+25);
                    gate35_native_test_counts[4]=actual[i];
                    gate35_native_test_counts[5]=expected;
                }
                ++gate35_native_test_counts[1];
            }
        }
    }
}
#endif
