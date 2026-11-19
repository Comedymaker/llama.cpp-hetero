#pragma once
#include <cstdint>

namespace shard_projection_phone {

struct planes {
    uint8_t first;
    uint8_t second;
};

// Each byte holds four independent uint2 codes. Convert the SECOND-only
// coefficient into an equivalent FIRST+SECOND pair accepted by ARQ2R r3b.
// For each lane c, choose a,b so 4*a-6 + 2*b-3 == 2*c-3.
constexpr planes pack_second_only(uint8_t second) {
    unsigned first = 0;
    unsigned last = 0;
    for (unsigned sh = 0; sh < 8; sh += 2) {
        const unsigned c = (second >> sh) & 3;
        first |= (c == 3 ? 2u : 1u) << sh;
        last |= (c == 3 ? 2u : c + 1u) << sh;
    }
    return {uint8_t(first), uint8_t(last)};
}

constexpr bool verify_second_only() {
    for (int byte = 0; byte < 256; ++byte) {
        const auto r = pack_second_only(uint8_t(byte));
        for (int s = 0; s < 8; s += 2) {
            const int a = (r.first >> s) & 3, b = (r.second >> s) & 3;
            const int c = (byte >> s) & 3;
            if (4*a - 6 + 2*b - 3 != 2*c - 3) {
                return false;
            }
        }
    }
    return true;
}
static_assert(verify_second_only(), "ARQ2R second-only recoding must be lossless");

} // namespace shard_projection_phone
