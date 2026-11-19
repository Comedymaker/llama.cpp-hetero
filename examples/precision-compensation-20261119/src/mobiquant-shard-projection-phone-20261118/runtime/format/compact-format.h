#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <limits.h>
#include <stdlib.h>

namespace htp_mix_compact {
// Private nested 2/3-bit base + increment ABI. Legacy names: kQ2Bytes
// is the 2-bit-base increment, kQ4Bytes the 3-bit-base increment.
static constexpr size_t kHeaderBytes=4096, kQ2Bytes=256, kQ4Bytes=128;
static constexpr uint32_t kTensorTag=0x4e445031u, kQ4Flag=0x80000000u;
static constexpr uint32_t kBaseOnlyTensorTag=0x4e445032u;
static constexpr uint32_t kQ24DirectTag=0x4e445041u, kQ24BaseTag=0x4e445042u, kQ24ResidualTag=0x4e445043u;
#pragma pack(push,1)
struct file_header {
    char magic[8];
    uint32_t version,bits_low,bits_high,group;
    uint64_t k,n,tiles,payload_bytes,descriptor_bytes,data_bytes;
};
#pragma pack(pop)
static_assert(sizeof(file_header)==72,"compact file ABI");
inline bool is_q24(const file_header &h) { return !memcmp(h.magic,"HTPND24\0",8) || !memcmp(h.magic,"HTPNR24\0",8) || !memcmp(h.magic,"HTPNB24\0",8); }
inline bool q24_enabled() { const char *v=getenv("LLAMA_Q24_PRIVATE"); return v && !strcmp(v,"1"); }
inline bool is_base_only(const file_header &h) { return !memcmp(h.magic,"HTPNB23\0",8) || !memcmp(h.magic,"HTPNB24\0",8); }
inline uint32_t tag_for_header(const file_header &h) { if (!is_q24(h)) return is_base_only(h)?kBaseOnlyTensorTag:kTensorTag; return !memcmp(h.magic,"HTPNB24\0",8)?kQ24BaseTag:(!memcmp(h.magic,"HTPNR24\0",8)?kQ24ResidualTag:kQ24DirectTag); }
inline size_t descriptor_padded(size_t tiles) { return (tiles*4+127)&~size_t(127); }
inline bool valid_header(const file_header &h,uint64_t k,uint64_t n,uint64_t file_size) {
    const bool q24=is_q24(h);
    if((q24 ? (!q24_enabled() || h.bits_high!=4) : (q24_enabled() || (memcmp(h.magic,"HTPND23\0",8) && memcmp(h.magic,"HTPNB23\0",8)) || h.bits_high!=3))||h.version!=1||h.bits_low!=2||h.group!=32||
       !k||!n||k%32||n%32||h.k!=k||h.n!=n||k/32>UINT64_MAX/(n/32))return false;
    const uint64_t tiles=(k/32)*(n/32);
    // Descriptors use 31-bit payload offsets, and DSP fields use 32-bit sizes.
    if(tiles>UINT32_MAX/576u||tiles>SIZE_MAX/576u)return false;
    const uint64_t desc=descriptor_padded((size_t)tiles);
    return h.tiles==tiles&&h.descriptor_bytes==desc&&h.payload_bytes>=(q24?0:tiles*128)&&
      h.payload_bytes<=tiles*256&&h.payload_bytes<kQ4Flag&&
      h.data_bytes==(is_base_only(h)?desc:desc+h.payload_bytes)&&h.data_bytes<=UINT32_MAX&&
      file_size==kHeaderBytes+h.data_bytes;
}
inline uint32_t descriptor_at(const void *data,size_t tile) {
    uint32_t d;memcpy(&d,(const uint8_t*)data+tile*4,4);return d;
}
inline bool validate_data(const file_header &h,const void *data) {
    uint64_t offset=0;
    for(size_t t=0;t<h.tiles;++t){
        const uint32_t d=descriptor_at(data,t);const bool q4=(d&kQ4Flag)!=0;
        const size_t bytes=q4?(is_q24(h)?0:kQ4Bytes):kQ2Bytes;
        if((d&~kQ4Flag)!=offset||offset+bytes>h.payload_bytes)return false;
        offset+=bytes;
    }
    return offset==h.payload_bytes;
}
}

