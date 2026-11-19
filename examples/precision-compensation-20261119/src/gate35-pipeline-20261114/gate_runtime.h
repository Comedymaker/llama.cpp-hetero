#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct gate35_runtime gate35_runtime;
enum { GATE35_OK=0, GATE35_INVALID=1, GATE35_IO_OR_FORMAT=2, GATE35_INTERNAL=3 };
// Loads and validates all 24 files. On failure *out is NULL.
int gate35_create(const char *directory, gate35_runtime **out);
// Safe concurrently with predict/create/destroy; in-flight predictions finish.
// A destroyed or unknown handle is rejected; NULL is invalid.
int gate35_destroy(gate35_runtime *handle);
// rows: 1..64 contiguous rows of 4096 finite floats; per_token: rows*32 bytes;
// shared: 32 bytes. Buffers must not overlap. layer is 8..31.
// Shared state is max across tokens per shard, without a hard 3.5-bit cap.
// 3.5 bits is a calibration mean, not a per-batch union budget guarantee.
int gate35_predict_batch(gate35_runtime *handle, unsigned layer, const float *input,
                         size_t rows, uint8_t *per_token, uint8_t *shared);
#ifdef __cplusplus
}
#endif
