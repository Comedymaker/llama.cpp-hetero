#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

// G351 is deliberately distinct from the private Q2/Q4 compact formats.
namespace gate35_format {
constexpr uint32_t tensor_tag = 0x47333531u;
constexpr size_t header_bytes = 4096;
constexpr uint32_t offset_mask = 0x3fffffffu;
#pragma pack(push, 1)
struct increment_header {
    char magic[8];
    uint32_t version, bits_low, bits_high, group;
    uint64_t k, n, tiles, payload_bytes, descriptor_bytes, data_bytes;
};
#pragma pack(pop)
static_assert(sizeof(increment_header) == 72, "G351 increment ABI");

inline bool valid_header(const increment_header & h, uint64_t k, uint64_t n, uint64_t file_bytes) {
    if (std::memcmp(h.magic, "G35INC1\0", 8) || h.version != 1 || h.bits_low != 2 ||
        h.bits_high != 6 || h.group != 32 || !k || !n || k % 32 || n % 32 ||
        h.k != k || h.n != n || k / 32 > UINT64_MAX / (n / 32)) return false;
    const uint64_t tiles = (k / 32) * (n / 32);
    if (tiles % 32 || tiles > (uint64_t(offset_mask) + 1) / 512 ||
        tiles > (std::numeric_limits<size_t>::max() - 127) / 512) return false;
    const uint64_t descriptors = (tiles * 4 + 127) & ~uint64_t(127);
    return h.tiles == tiles && h.payload_bytes == tiles * 512 &&
        h.descriptor_bytes == descriptors && h.data_bytes == descriptors + h.payload_bytes &&
        file_bytes == header_bytes + h.payload_bytes;
}

// Descriptors index a shard-major payload, while tile IDs remain N-major/K-minor.
// All 32 shards must have equal tile counts; split means sharding along K.
inline bool make_descriptors(void * dst, size_t capacity, uint64_t k, uint64_t n,
                             bool split, const uint8_t states[32]) {
    if (!dst || !states || !k || !n || k % 32 || n % 32) return false;
    const uint64_t kt = k / 32, nt = n / 32;
    if ((split ? kt : nt) % 32 || kt > UINT64_MAX / nt) return false;
    const uint64_t tiles = kt * nt;
    if (tiles > (uint64_t(offset_mask) + 1) / 512 || tiles > (SIZE_MAX - 127) / 4) return false;
    const size_t desc = (size_t(tiles) * 4 + 127) & ~size_t(127);
    if (capacity < desc) return false;
    for (unsigned s = 0; s < 32; ++s) if (states[s] > 2) return false;
    std::memset(dst, 0, desc);
    const uint64_t per_shard = tiles / 32;
    uint64_t ordinals[32] = {};
    for (uint64_t t = 0; t < tiles; ++t) {
        const uint64_t axis = split ? t % kt : t / kt;
        const unsigned shard = unsigned(axis / ((split ? kt : nt) / 32));
        const uint64_t offset = uint64_t(shard) * per_shard * 512 + ordinals[shard]++ * 256;
        if (offset > offset_mask) return false;
        const uint32_t d = uint32_t(offset) | (uint32_t(states[shard]) << 30);
        std::memcpy(static_cast<uint8_t *>(dst) + t * 4, &d, sizeof d);
    }
    return true;
}
} // namespace gate35_format
