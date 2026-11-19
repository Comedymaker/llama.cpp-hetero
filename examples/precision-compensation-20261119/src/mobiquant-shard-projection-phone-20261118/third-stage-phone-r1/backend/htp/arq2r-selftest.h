// Optional diagnostic build: output checks, errors, first scale/base/codes/result.
static uint32_t arq2r_counts[8];
static uint16_t arq2r_fp32_reference(uint16_t scale,unsigned b,unsigned c1,unsigned c2,unsigned stage) {
    union { uint16_t u; __fp16 h; } s={.u=scale},o;
    volatile float d=(float)s.h;
    volatile __fp16 bh=(__fp16)(d*(float)((int)b-2));
    volatile float value=(float)bh;
    if(stage==0) { o.h=bh; return o.u; }
    volatile float absd=d<0?-d:d;
    volatile float step1=(scale&0x7fff)?(absd*0.5f)*((float)c1-1.5f):0.0f; value=value+step1;
    if(stage==2) { volatile float step2=(scale&0x7fff)?(absd*0.25f)*((float)c2-1.5f):0.0f; value=value+step2; }
    o.h=(__fp16)value; return o.u;
}
static void arq2r_check(uint16_t scale,unsigned b,unsigned c1,unsigned c2,unsigned stage,uint16_t got) {
    uint16_t want=arq2r_fp32_reference(scale,b,c1,c2,stage); ++arq2r_counts[0];
    if(got!=want) {
        if(!arq2r_counts[1]) { arq2r_counts[2]=scale; arq2r_counts[3]=b;
            arq2r_counts[4]=c1;arq2r_counts[5]=c2+(stage<<8);arq2r_counts[6]=got;arq2r_counts[7]=want; }
        ++arq2r_counts[1];
    }
}
static unsigned arq2r_test_code(unsigned r,unsigned k,unsigned pass) {
    return ((((r*32+k)*405u+173u)&1023u)>>(pass*2))&3u;
}
static void arq2r_test_worker(unsigned nth,unsigned ith,void *data) {
    (void)nth;(void)data;if(ith)return;
    // Real 24-row padded tiles must stay vectorized. The same masking must
    // never hide a zero/subnormal/out-of-range scale in a live row.
    uint16_t padtest[64] __attribute__((aligned(128)));
    for(unsigned i=0;i<64;++i)padtest[i]=i<48?0x2000:0;
    const HVX_VectorPred active24=Q6_Q_vsetq_R(24*4);
    HVX_Vector guarded=Q6_V_vmux_QVV(active24,hvx_vmem(padtest),Q6_Vh_vsplat_R(0x1000));
    ++arq2r_counts[0]; if(!arq2r_fast_scales(guarded))++arq2r_counts[1];
    const uint16_t edge[4]={0,1,0x0400,0x7800};
    for(unsigned j=0;j<4;++j) {
        padtest[0]=edge[j];
        guarded=Q6_V_vmux_QVV(active24,hvx_vmem(padtest),Q6_Vh_vsplat_R(0x1000));
        ++arq2r_counts[0]; if(arq2r_fast_scales(guarded))++arq2r_counts[1];
    }
    uint16_t base[64] __attribute__((aligned(128))),c1[64] __attribute__((aligned(128)));
    uint16_t c2[64] __attribute__((aligned(128))),out[64] __attribute__((aligned(128)));
    uint8_t byte_b[128] __attribute__((aligned(128))),byte_c1[128] __attribute__((aligned(128)));
    uint8_t byte_c2[128] __attribute__((aligned(128)));
    for(unsigned j=0;j<128;++j) { byte_b[j]=(j/16)%4;byte_c1[j]=(j/4)%4;byte_c2[j]=j%4; }
    const HVX_Vector bb=hvx_vmem(byte_b),bc1=hvx_vmem(byte_c1),bc2=hvx_vmem(byte_c2);
    for(unsigned i=0;i<64;++i){base[i]=i/16;c1[i]=(i/4)%4;c2[i]=i%4;}
    const HVX_Vector vb=hvx_vmem(base),v1=hvx_vmem(c1),v2=hvx_vmem(c2);
    for(unsigned scale=0;scale<65536;++scale) {
        if((scale&0x7c00)==0x7c00)continue;
        HVX_Vector sv=Q6_Vh_vsplat_R(scale); bool fast=arq2r_fast_scales(sv);
        hvx_vmem(out)=arq2_scale_codes(sv,vb);
        for(unsigned j=0;j<64;++j)arq2r_check(scale,base[j],0,0,0,out[j]);
        for(unsigned stage=1;stage<=2;++stage) {
            hvx_vmem(out)=arq2r_product(sv,vb,v1,v2,stage,fast);
            for(unsigned j=0;j<64;++j) arq2r_check(scale,base[j],c1[j],c2[j],stage,out[j]);
            if(fast) {
                const HVX_Vector cb=arq2r_byte_coeff(bb,bc1,bc2,arq2r_byte_signs(sv),stage);
                const HVX_VectorPair cw=Q6_Wh_vunpack_Vb(cb);
                for(unsigned half=0;half<2;++half) {
                    hvx_vmem(out)=arq2r_native_coeff(sv,half?Q6_V_hi_W(cw):Q6_V_lo_W(cw));
                    for(unsigned j=0;j<64;++j) { const unsigned idx=half*64+j;
                        arq2r_check(scale,byte_b[idx],byte_c1[idx],byte_c2[idx],stage,out[j]); }
                }
            }
        }
    }
    uint8_t tile[ARQ2R_RAW_STRIDE] __attribute__((aligned(128)));
    uint16_t got[1024] __attribute__((aligned(128)));
    tiled_dequantize_state_t s={0}; s.aligned_tile_size=ARQ2R_RAW_STRIDE;
    s.src=tile;s.dst=(__fp16*)got;
    for(unsigned kt=0;kt<352;++kt)for(unsigned stage=0;stage<=2;++stage)for(unsigned pass=0;pass<5;++pass) {
        const unsigned ct=kt%11==10?10:0;
        for(unsigned cp=0;cp<8;++cp)for(unsigned r=0;r<32;++r) {
            unsigned x[3]={0,0,0};
            for(unsigned j=0;j<4;++j)for(unsigned z=0;z<3;++z)
                x[z]|=arq2r_test_code((r+z*7)%32,cp*4+j,(pass+z)%5)<<(2*j);
            tile[ARQ2R_BASE_OFFSET+cp*32+r]=x[0];tile[ARQ2R_STAGE1_OFFSET+cp*32+r]=x[1];tile[ARQ2R_STAGE2_OFFSET+cp*32+r]=x[2];
        }
        for(unsigned r=0;r<32;++r){
            ((uint16_t*)(tile+ARQ2R_SCALE_A_OFFSET))[r]=(ct%11==10 && r>=24)?0:0x2000+r;
            ((uint16_t*)(tile+ARQ2R_SCALE_B_OFFSET))[r]=(ct%11==10 && r>=24)?0:0xa400+r;
        }
        // Mix genuine exceptional scales into valid rows on selected passes.
        unsigned phys=kt*32,cut=32-(((phys/352)*344+phys%352)%32);
        if(pass==0) { ((uint16_t*)(tile+ARQ2R_SCALE_A_OFFSET))[0]=1; ((uint16_t*)(tile+ARQ2R_SCALE_B_OFFSET))[1]=0x7800; }
        if(pass==1) { ((uint16_t*)(tile+ARQ2R_SCALE_A_OFFSET))[0]=0x8000; ((uint16_t*)(tile+ARQ2R_SCALE_B_OFFSET))[1]=0x0400; }
        // Keep all live lanes normal while varying signs independently in
        // each bank, exercising per-row sign packing in the HVX fast path.
        if(pass==3 || pass==4) for(unsigned r=0;r<(ct%11==10?24u:32u);++r) {
            if(pass==3 ? (r&1u) : (r%3u==1u)) ((uint16_t*)(tile+ARQ2R_SCALE_A_OFFSET))[r]^=0x8000;
            if(pass==3 ? (r%3u==2u) : (r&1u)) ((uint16_t*)(tile+ARQ2R_SCALE_B_OFFSET))[r]^=0x8000;
        }
        tile[ARQ2R_META_OFFSET]=stage;tile[ARQ2R_META_OFFSET+1]=ct%11==10?24:32;
        tile[ARQ2R_META_OFFSET+2]=kt%11==10?24:32;tile[ARQ2R_META_OFFSET+3]=cut;
        dequantize_tiled_weight_to_fp16_task_arq2r(&s,0,1);
        for(unsigned k=0;k<32;++k)for(unsigned r=0;r<32;++r) {
            if(kt%11==10 && (r>=24 || k>=24)) { ++arq2r_counts[0]; if(got[(k/2)*64+r*2+k%2])++arq2r_counts[1];continue; }
            unsigned b=arq2r_test_code(r,k,pass),v1c=arq2r_test_code((r+7)%32,k,(pass+1)%5),v2c=arq2r_test_code((r+14)%32,k,(pass+2)%5);
            uint16_t scale=((uint16_t*)(tile+(k<cut?ARQ2R_SCALE_A_OFFSET:ARQ2R_SCALE_B_OFFSET)))[r];
            arq2r_check(scale,b,v1c,v2c,stage,got[(k/2)*64+r*2+k%2]);
        }
    }
}
