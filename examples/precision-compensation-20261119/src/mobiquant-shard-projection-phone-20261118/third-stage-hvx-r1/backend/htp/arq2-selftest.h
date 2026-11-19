// Diagnostic build only. Output: checks, errors, first scale, code, actual, expected.
static uint32_t arq2_test_counts[6];
static uint16_t arq2_test_reference(uint16_t scale, unsigned code) {
    uint32_t mag=scale&0x7fff, sign=(scale&0x8000) ^ (code<2 ? 0x8000 : 0);
    if (code==2) mag=0;
    else if (code==0) {
        if (mag<0x400) mag*=2;
        else if (mag>=0x7800) mag=0x7c00;
        else mag+=0x400;
    }
    return (uint16_t)(sign|mag);
}
static void arq2_test_compare(uint16_t scale,unsigned code,uint16_t actual) {
    const uint16_t expected=arq2_test_reference(scale,code);
    ++arq2_test_counts[0];
    if (actual!=expected) {
        if (!arq2_test_counts[1]) {
            arq2_test_counts[2]=scale; arq2_test_counts[3]=code;
            arq2_test_counts[4]=actual; arq2_test_counts[5]=expected;
        }
        ++arq2_test_counts[1];
    }
}
static unsigned arq2_test_code(unsigned r,unsigned k,unsigned pass) {
    // Four independent bit pairs of a bijective 10-bit row/column label.
    const unsigned label=((r*32+k)*405u+173u)&1023u;
    return (label>>(pass*2))&3u;
}
static void arq2_test_worker(unsigned nth,unsigned ith,void *arg) {
    (void)nth; (void)arg; if (ith) return;
    uint16_t codes[64] __attribute__((aligned(128)));
    uint16_t got[64] __attribute__((aligned(128)));
    for (unsigned i=0;i<64;++i) codes[i]=i%4;
    for (unsigned scale=0;scale<65536;++scale) {
        if ((scale&0x7c00)==0x7c00) continue;
        hvx_vmem(got)=arq2_scale_codes(Q6_Vh_vsplat_R(scale),hvx_vmem(codes));
        for (unsigned i=0;i<4;++i) arq2_test_compare((uint16_t)scale,i,got[i]);
    }
    uint8_t tile[384] __attribute__((aligned(128)));
    uint16_t output[1024] __attribute__((aligned(128)));
    tiled_dequantize_state_t state={0};
    state.src=tile; state.dst=(__fp16 *)output; state.aligned_tile_size=384;
    state.tile_size=384; state.row_stride=44*384; state.weight_type=HTP_TYPE_ARQ2_SPLIT;
    for (unsigned kt=0;kt<352;++kt) for (unsigned pass=0;pass<5;++pass) {
        for (unsigned cp=0;cp<8;++cp) for (unsigned r=0;r<32;++r) {
            unsigned packed=0;
            for (unsigned j=0;j<4;++j) packed|=arq2_test_code(r,cp*4+j,pass)<<(2*j);
            tile[cp*32+r]=(uint8_t)packed;
        }
        for (unsigned r=0;r<32;++r) {
            ((uint16_t *)(tile+256))[r]=(uint16_t)(0x2000+r);
            ((uint16_t *)(tile+320))[r]=(uint16_t)(0xa400+r);
        }
        state.residual_first_tile=kt;
        dequantize_tiled_weight_to_fp16_task_arq2(&state,0,1);
        const unsigned start=kt*32, original=(start/352)*344+start%352;
        const unsigned cut=32-original%32;
        for (unsigned k=0;k<32;++k) for (unsigned r=0;r<32;++r) {
            const uint16_t scale=((uint16_t *)(tile+(k<cut?256:320)))[r];
            arq2_test_compare(scale,arq2_test_code(r,k,pass),output[(k/2)*64+r*2+k%2]);
        }
    }
}
