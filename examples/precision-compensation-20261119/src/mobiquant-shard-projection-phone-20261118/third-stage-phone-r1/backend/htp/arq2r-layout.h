#ifndef ARQ2R_LAYOUT_H
#define ARQ2R_LAYOUT_H
// Internal VTCM staging only: disk and host transport remain unchanged.
// Match the mature G351 plane layout; retain a second scale bank for global-G32 down tiles.
#define ARQ2R_RAW_STRIDE 1024u
#define ARQ2R_EXT_STRIDE 1280u
#define ARQ2R_STAGE3_OFFSET 1024u
#define ARQ2R_BASE_OFFSET 0u
#define ARQ2R_STAGE1_OFFSET 256u
#define ARQ2R_STAGE2_OFFSET 512u
#define ARQ2R_SCALE_A_OFFSET 768u
#define ARQ2R_SCALE_B_OFFSET 832u
#define ARQ2R_META_OFFSET 896u
// Four bytes: stage(0/1/2), valid output rows, valid K columns, scale-A K cutoff.
#endif
