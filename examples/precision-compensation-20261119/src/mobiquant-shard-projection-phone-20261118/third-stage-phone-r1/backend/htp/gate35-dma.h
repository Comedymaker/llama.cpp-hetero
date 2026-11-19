// G351 staging helpers.  This ABI is distinct from the older compact MIX ABI.
// Enabled only by the explicit GATE35_ENABLE or diagnostic build flag.
#ifndef HTP_GATE35_DMA_H
#define HTP_GATE35_DMA_H

#define GATE35_MARKER 0x47333531u
#define GATE35_RAW_STRIDE 1024u
#define GATE35_BASE_STRIDE 320u
#define GATE35_STAGE_BYTES 256u
#ifndef GATE35_FAST_PREP
#define GATE35_FAST_PREP 0
#endif
#ifndef GATE35_R11_PREP
#define GATE35_R11_PREP 0
#endif

static inline size_t gate35_map_bytes(size_t tiles) {
    return (tiles * sizeof(uint32_t) + 127u) & ~(size_t)127u;
}

// The stage can change on every invocation, so never cache this validation.
// In particular stage zero does not imply its offset points at readable data.
static bool gate35_validate_descriptors(const uint32_t *desc, size_t tiles,
                                        size_t weight_size, size_t base_size) {
    if (!desc || !tiles || tiles % 32 || tiles > (SIZE_MAX - 127u) / 4u ||
        tiles > SIZE_MAX / 512u || tiles > SIZE_MAX / GATE35_BASE_STRIDE)
        return false;
    const size_t map = gate35_map_bytes(tiles);
    const size_t payload = tiles * 512u;
    if (map > weight_size || payload > weight_size - map ||
        base_size < tiles * GATE35_BASE_STRIDE || payload > (1u << 30))
        return false;
    const size_t delta = tiles / 32u * GATE35_STAGE_BYTES;
    for (size_t i = 0; i < tiles; ++i) {
        const uint32_t d = desc[i], stage = d >> 30;
        const size_t off = d & 0x3fffffffu;
        if (stage > 2) return false;
        bool wrong_segment=false;
        if (stage) {
#if GATE35_R11_PREP
            // floor(off/delta) is odd exactly for the stage-2 half of a shard.
            if (delta == 131072u) wrong_segment=(off & 131072u)!=0;
            else if (delta == 360448u) wrong_segment=((off / 360448u)&1u)!=0;
            else wrong_segment=off % (2u*delta) >= delta;
#elif GATE35_FAST_PREP
            if (2u*delta == 262144u) wrong_segment=off % 262144u >= delta;
            else if (2u*delta == 720896u) wrong_segment=off % 720896u >= delta;
            else wrong_segment=off % (2u*delta) >= delta;
#else
            wrong_segment=off % (2u*delta) >= delta;
#endif
        }
        if (stage && ((off & 255u) || wrong_segment ||
            off > payload - GATE35_STAGE_BYTES ||
            (stage == 2 && (delta > payload - GATE35_STAGE_BYTES - off))))
            return false;
    }
    return true;
}

typedef struct {
    const uint8_t *base;
    size_t k_tiles;
    size_t k;
    size_t n;
    size_t arq2r_stride;
    struct { void *raw; uint32_t pending_runs; } chunk[2];
    uint32_t head, count;
} gate35_dma_state;

static bool gate35_dma_retire_one(struct htp_context *ctx, gate35_dma_state *s) {
    for (uint32_t i = 0; i < s->count; ++i) {
        const uint32_t j = (s->head + i) & 1u;
        if (s->chunk[j].pending_runs) {
            dma_queue_pop(ctx->dma[0]);
            --s->chunk[j].pending_runs;
            return true;
        }
    }
    return false;
}

static bool gate35_dma_transfer(struct htp_context *ctx, gate35_dma_state *s,
                                uint32_t chunk, void *dst, const void *src,
                                size_t src_stride, size_t bytes, size_t rows) {
    // DMA nrows is a 16-bit field on both supported descriptor revisions.
    // Count each submitted descriptor separately in the logical FIFO.
    for (size_t done = 0; done < rows;) {
        const size_t batch = rows - done > 65535u ? 65535u : rows - done;
        while (!dma_queue_push(ctx->dma[0],
                               dma_make_ptr((uint8_t *)dst + done * GATE35_RAW_STRIDE,
                                            (const uint8_t *)src + done * src_stride),
                               GATE35_RAW_STRIDE, src_stride, bytes, batch)) {
            if (!gate35_dma_retire_one(ctx, s)) return false;
        }
        ++s->chunk[chunk].pending_runs;
#if GATE35_DIAG_TIMING
        ++g35_timing.descriptors;
#endif
        done += batch;
    }
    return true;
}

// Caller must validate descriptors and geometry before any push.  Stage-zero
// slots do not issue a residual transfer; stale slot bytes are never decoded.
static bool gate35_dma_push(struct htp_context *ctx, gate35_dma_state *s,
                            void *raw, const uint8_t *weight, size_t first,
                            size_t count, size_t tiles, size_t *payload_bytes) {
    if (!s->base || !s->k_tiles || s->count >= 2 || first > tiles || count > tiles - first)
        return false;
    const uint32_t *desc = (const uint32_t *)weight;
    const uint8_t *payload = weight + gate35_map_bytes(tiles);
    const size_t delta = tiles / 32u * GATE35_STAGE_BYTES;
    const uint32_t chunk = (s->head + s->count) & 1u;
    s->chunk[chunk].raw = raw;
    s->chunk[chunk].pending_runs = 0;
    ++s->count;
#if GATE35_FAST_PREP
    size_t kt=first % s->k_tiles, nt=first / s->k_tiles;
    size_t kt_phase=kt % 11u, nt_phase=nt % 11u;
#endif
    for (size_t j = 0; j < count; ++j) {
        const size_t t = first + j;
        const uint32_t stage = desc[t] >> 30;
        uint8_t *slot = (uint8_t *)raw + j * GATE35_RAW_STRIDE;
#if GATE35_FAST_PREP
#if GATE35_R11_PREP
        // 832 is 4-byte aligned in the 1024-byte VTCM slot. Byte 835 is
        // reserved/unread; clear it while storing the three ABI bytes once.
        const uint32_t meta=stage |
            ((uint32_t)(s->n == 11264u && nt_phase == 10u ? 24 : 32)<<8) |
            ((uint32_t)(s->k == 11264u && kt_phase == 10u ? 24 : 32)<<16);
        memcpy(slot+832,&meta,sizeof(meta));
#else
        slot[832] = (uint8_t)stage;
        slot[833] = (uint8_t)(s->n == 11264u && nt_phase == 10u ? 24 : 32);
        slot[834] = (uint8_t)(s->k == 11264u && kt_phase == 10u ? 24 : 32);
#endif
        if (++kt == s->k_tiles) {
            kt=0; kt_phase=0;
            if (++nt_phase==11u) nt_phase=0;
        } else if (++kt_phase==11u) kt_phase=0;
#else
        const size_t kt = t % s->k_tiles, nt = t / s->k_tiles;
        slot[832] = (uint8_t)stage;
        slot[833] = (uint8_t)(s->n == 11264u && nt % 11u == 10u ? 24 : 32);
        slot[834] = (uint8_t)(s->k == 11264u && kt % 11u == 10u ? 24 : 32);
#endif
        *payload_bytes += stage * 256u;
    }
    // Resident base records are contiguous regardless of shard state. Two
    // strided descriptors transfer all base planes and all scales in a chunk.
    if (!gate35_dma_transfer(ctx, s, chunk, raw, s->base + first * 320u,
                             320u, 256u, count) ||
        !gate35_dma_transfer(ctx, s, chunk, (uint8_t *)raw + 768,
                             s->base + first * 320u + 256u, 320u, 64u, count))
        return false;
    // Each stage is independently grouped only across adjacent selected tiles
    // whose offsets are exactly contiguous. Stage-zero payload is never read.
    for (unsigned stage = 1; stage <= 2; ++stage) {
        for (size_t j = 0; j < count;) {
            const uint32_t d = desc[first + j];
            if ((d >> 30) < stage) { ++j; continue; }
            const size_t off = d & 0x3fffffffu;
            size_t run = 1;
            while (j + run < count) {
                const uint32_t next = desc[first + j + run];
                if ((next >> 30) < stage ||
                    (size_t)(next & 0x3fffffffu) != off + run * 256u) break;
                ++run;
            }
            const size_t src_off = off + (stage == 2 ? delta : 0);
            if (!gate35_dma_transfer(ctx, s, chunk,
                                     (uint8_t *)raw + j * GATE35_RAW_STRIDE + stage * 256u,
                                     payload + src_off, 256u, 256u, run)) return false;
            j += run;
        }
    }
    return true;
}

static void *gate35_dma_pop(struct htp_context *ctx, gate35_dma_state *s) {
    if (!s->count) return NULL;
    const uint32_t chunk = s->head;
    while (s->chunk[chunk].pending_runs)
        if (!gate35_dma_retire_one(ctx, s)) return NULL;
    void *raw = s->chunk[chunk].raw;
    s->head = (s->head + 1u) & 1u;
    --s->count;
    return raw;
}
#endif
