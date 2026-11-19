#ifndef HTP_ARQ2R_DMA_H
#define HTP_ARQ2R_DMA_H
#include "arq2r-layout.h"
#if ARQ2R_RAW_STRIDE != GATE35_RAW_STRIDE
#error "ARQ2R reuses G351 DMA transfer and requires identical raw stride"
#endif

// Identical FIFO accounting to gate35, but ARQ2R has a variable slot stride.
static bool arq2r_transfer(struct htp_context *ctx, gate35_dma_state *s,
                           uint32_t chunk, void *dst, const void *src,
                           size_t src_stride, size_t bytes, size_t rows) {
    const size_t stride=s->arq2r_stride;
    for (size_t done=0;done<rows;) {
        const size_t batch=rows-done>65535u?65535u:rows-done;
        while (!dma_queue_push(ctx->dma[0],
                dma_make_ptr((uint8_t *)dst+done*stride,(const uint8_t *)src+done*src_stride),
                stride,src_stride,bytes,batch)) {
            if (!gate35_dma_retire_one(ctx,s)) return false;
        }
        ++s->chunk[chunk].pending_runs;
        done+=batch;
    }
    return true;
}

// Reuse G351's two-chunk FIFO accounting and bounded queue-full retirement.
// A chunk owns its raw slot until pop drains every submitted DMA descriptor.
static bool arq2r_dma_push(struct htp_context *ctx, gate35_dma_state *s,
                           void *raw,const uint8_t *base,const struct htp_tensor *aux,
                           size_t first,size_t count,size_t tiles,uint32_t base_tile) {
    if(!s || !raw || !base || !aux || !aux->data || !s->k_tiles || s->count>=2 ||
       first>tiles || count>tiles-first || (base_tile!=320 && base_tile!=384)) return false;
    const uint32_t *map=(const uint32_t *)aux->data;
    const uint8_t *payload=(const uint8_t *)aux->data;
    const uint32_t chunk=(s->head+s->count)&1u;
    s->chunk[chunk].raw=raw;s->chunk[chunk].pending_runs=0;++s->count;
    size_t kt=first%s->k_tiles,nt=first/s->k_tiles;
    size_t kt_phase=kt%11u,nt_phase=nt%11u;
    uint32_t cut=s->k==11264u ? 32u-(uint32_t)(((kt/11u)*24u)&31u) : 32u;
    for(size_t i=0;i<count;++i) {
        const uint32_t e=map[first+i],stage=e==UINT32_MAX?0u:e&127u;
        const uint32_t valid_r=s->n==11264u && nt_phase==10u?24u:32u;
        const uint32_t valid_k=s->k==11264u && kt_phase==10u?24u:32u;
        const uint32_t metadata=stage|(valid_r<<8)|(valid_k<<16)|(cut<<24);
        memcpy((uint8_t *)raw+i*s->arq2r_stride+ARQ2R_META_OFFSET,&metadata,sizeof(metadata));
        if(++kt==s->k_tiles){kt=0;kt_phase=0;cut=32;if(++nt_phase==11u)nt_phase=0;}
        else if(++kt_phase==11u){kt_phase=0;if(s->k==11264u)cut=cut==32u?8u:cut+8u;}
    }
    if(!arq2r_transfer(ctx,s,chunk,(uint8_t *)raw+ARQ2R_BASE_OFFSET,
                            base+first*base_tile,base_tile,256,count) ||
       !arq2r_transfer(ctx,s,chunk,(uint8_t *)raw+ARQ2R_SCALE_A_OFFSET,
                            base+first*base_tile+256,base_tile,base_tile==384?128:64,count))return false;
    for(unsigned level=1;level<=3;++level) for(size_t i=0;i<count;) {
        const uint32_t e=map[first+i], tag=e&127u;
        const unsigned mask=e==UINT32_MAX?0u:(tag>=20u?tag&7u:(1u<<tag)-1u);
        if (!(mask & (1u<<(level-1)))) { ++i; continue; }
        const size_t planes=__builtin_popcount(mask), offset=e&~127u;
        const size_t plane=__builtin_popcount(mask & ((1u<<(level-1))-1u));
        const size_t stride=planes*256u;
        size_t run=1;
        while(i+run<count) {
            const uint32_t next=map[first+i+run];
            if(next==UINT32_MAX || (next&127u)!=tag ||
               (next&~127u)!=offset+run*stride) break;
            ++run;
        }
        const size_t dst_offset=level==3?ARQ2R_STAGE3_OFFSET:level*256u;
        if(!arq2r_transfer(ctx,s,chunk,(uint8_t *)raw+i*s->arq2r_stride+dst_offset,
                payload+offset+plane*256u,stride,256u,run))return false;
        i+=run;
    }
    return true;
}

static void *arq2r_dma_pop(struct htp_context *ctx,gate35_dma_state *s) {
    return gate35_dma_pop(ctx,s);
}

#endif
