#include "compact-format.h"
#include <cassert>
#include <vector>
using namespace htp_mix_compact;
int main() {
  static_assert(576 >= 576 && 577 < 640, "marker outside payload and inside VTCM stride");
  file_header h{}; memcpy(h.magic,"HTPCM34\0",8); h.version=1; h.bits_low=3; h.bits_high=4; h.group=32;
  h.k=64;h.n=32;h.tiles=2;h.descriptor_bytes=descriptor_padded(2);h.payload_bytes=448+576;h.data_bytes=h.descriptor_bytes+h.payload_bytes;
  std::vector<uint8_t> d(h.data_bytes); uint32_t a=0,b=kQ4Flag|448;memcpy(d.data(),&a,4);memcpy(d.data()+4,&b,4);
  assert(valid_header(h,64,32,4096+h.data_bytes));assert(validate_data(h,d.data()));
  d[h.descriptor_bytes+448+574]=0x55;d[h.descriptor_bytes+448+575]=0x7e;assert(!validate_data(h,d.data()));
  d[h.descriptor_bytes+448+574]=0;d[h.descriptor_bytes+448+575]=0;assert(validate_data(h,d.data()));
  b=kQ4Flag|449;memcpy(d.data()+4,&b,4);assert(!validate_data(h,d.data()));
}
