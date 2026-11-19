// Diagnostic return test: [checks, mismatches, first scale, code, got, want].
// 6/7 count native-qfloat errors for exponent 0 / 1..30 respectively.
static uint32_t arq24_test_counts[8];
static uint16_t arq24_reference(uint16_t s,unsigned code) {
    int c=(int)code-8;
    uint16_t sign=(s&0x8000u)^(c<0?0x8000u:0);
    unsigned exp=(s>>10)&31u, frac=s&1023u;
    uint64_t v=(uint64_t)(exp?1024+frac:frac)*(unsigned)(c<0?-c:c);
    if (exp) v<<=exp-1;
    if (v<1024) return sign|(uint16_t)v;
    unsigned len=0; for (uint64_t q=v;q;q>>=1) ++len;
    unsigned shift=len-11;
    uint64_t mant=v>>shift;
    if (shift) {
        uint64_t rem=v&(((uint64_t)1<<shift)-1), halfway=(uint64_t)1<<(shift-1);
        if (rem>halfway || (rem==halfway && (mant&1))) ++mant;
    }
    if (mant>=2048) { mant>>=1; ++shift; }
    unsigned out_exp=shift+1;
    if (out_exp>=31) return sign|0x7c00;
    return sign|(out_exp<<10)|(uint16_t)(mant-1024);
}
static void arq24_check(uint16_t scale,unsigned code,uint16_t actual) {
    const uint16_t expected=arq24_reference(scale,code);
    ++arq24_test_counts[0];
    if (actual!=expected) {
        if (!arq24_test_counts[1]) {
            arq24_test_counts[2]=scale; arq24_test_counts[3]=code;
            arq24_test_counts[4]=actual; arq24_test_counts[5]=expected;
        }
        ++arq24_test_counts[1];
    }
}
static unsigned arq24_test_code(unsigned r,unsigned k,unsigned pass) {
    return ((((r*32+k)*405u+173u)&1023u)>>(pass*2))&3u;
}
static void arq24_test_worker(unsigned n,unsigned i,void *data) {
    (void)n; (void)data; if (i) return;
    int16_t coeff[64] __attribute__((aligned(128)));
    uint16_t actual[64] __attribute__((aligned(128)));
    for (unsigned j=0;j<64;++j) coeff[j]=(int16_t)((int)(j%16)-8);
    const HVX_Vector coeffs=hvx_vmem(coeff);
    const HVX_Vector v=Q6_Vhf_equals_Vh(coeffs);
    for (unsigned scale=0;scale<65536;++scale) {
        if ((scale&0x7c00)==0x7c00) continue;
        const HVX_Vector native=Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v,Q6_Vh_vsplat_R(scale)));
        hvx_vmem(actual)=native;
        for (unsigned code=0;code<16;++code)
            if (actual[code]!=arq24_reference((uint16_t)scale,code))
                ++arq24_test_counts[(scale&0x7c00)?7:6];
        const HVX_Vector scales=Q6_Vh_vsplat_R(scale);
        hvx_vmem(actual)=arq24_scale_codes(scales,coeffs,arq24_scales_native_safe(scales));
        for (unsigned code=0;code<16;++code) arq24_check((uint16_t)scale,code,actual[code]);
    }
    uint8_t tile[640] __attribute__((aligned(128)));
    uint16_t out[1024] __attribute__((aligned(128)));
    uint32_t map[352]; for (unsigned t=0;t<352;++t) map[t]=0;
    tiled_dequantize_state_t state={0};
    state.src=tile; state.dst=(__fp16 *)out; state.aligned_tile_size=640;
    state.tile_size=384; state.row_stride=44*384; state.weight_type=HTP_TYPE_ARQ2_SPLIT;
    state.arq24_map=map;
    for (unsigned kt=0;kt<352;++kt) for (unsigned pass=0;pass<5;++pass) {
        for (unsigned cp=0;cp<16;++cp) for (unsigned r=0;r<32;++r)
            tile[cp*32+r]=(uint8_t)(arq24_test_code(r,2*cp,pass)|(arq24_test_code(r,2*cp+1,pass)<<4));
        for (unsigned r=0;r<32;++r) {
            ((uint16_t *)(tile+512))[r]=(uint16_t)(0x2000+r);
            ((uint16_t *)(tile+576))[r]=(uint16_t)(0xa400+r);
        }
        state.residual_first_tile=kt;
        dequantize_tiled_weight_to_fp16_task_arq24(&state,0,1);
        const unsigned start=kt*32, cut=32-(((start/352)*344+start%352)%32);
        for (unsigned k=0;k<32;++k) for (unsigned r=0;r<32;++r) {
            uint16_t scale=((uint16_t *)(tile+(k<cut?512:576)))[r];
            arq24_check(scale,arq24_test_code(r,k,pass),out[(k/2)*64+r*2+k%2]);
        }
    }
}
