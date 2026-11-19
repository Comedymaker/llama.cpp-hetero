"""Independent host checks for ARQ2 binary16 arithmetic and split groups."""
import math
import struct

def half(bits):
    return struct.unpack('<e', struct.pack('<H', bits))[0]

def bits(value):
    try:
        return struct.unpack('<H', struct.pack('<e', value))[0]
    except OverflowError:
        return 0xfc00 if value < 0 else 0x7c00

def kernel(scale, code):
    sign = (scale & 0x8000) ^ (0x8000 if code < 2 else 0)
    mag = scale & 0x7fff
    if code == 2: mag = 0
    elif code == 0:
        if mag < 0x400: mag <<= 1
        elif mag >= 0x7800: mag = 0x7c00
        else: mag += 0x400
    return sign | mag

for scale in range(65536):
    if scale & 0x7c00 == 0x7c00: continue
    for code in range(4):
        got = kernel(scale, code)
        expected = bits(half(scale) * (code - 2))
        assert got == expected, (hex(scale), code, hex(got), hex(expected))

cuts = set()
for kt in range(352):
    physical = kt * 32
    orig = physical // 352 * 344 + physical % 352
    cut = 32 - orig % 32
    cuts.add(cut)
    for k in range(32):
        pos = physical + k
        if pos % 352 >= 344: continue
        original = pos // 352 * 344 + pos % 352
        assert (original // 32 == orig // 32) == (k < cut)
    assert cut % 8 == 0
assert cuts == {8, 16, 24, 32}
print('ARQ2 finite FP16 products and all physical split cuts: PASS')
