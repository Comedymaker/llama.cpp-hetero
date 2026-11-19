"""Exhaustive numerical model of the guarded FP32 path (not an HVX test)."""
import struct

def hf(bits):
    return struct.unpack('<e', struct.pack('<H', bits))[0]

def hb(value):
    return struct.unpack('<H', struct.pack('<e', value))[0]

def exact(scale, coeff):
    exp = scale >> 10
    units = (1024 + (scale & 1023)) << (exp - 1)
    v = units * abs(coeff)
    shift = max(4, v.bit_length() - 11)
    mant, rem = divmod(v, 1 << shift)
    if rem > (1 << (shift - 1)) or (rem == (1 << (shift - 1)) and mant & 1):
        mant += 1
    if mant >= 2048:
        mant >>= 1
        shift += 1
    return (0x8000 if coeff < 0 else 0) | ((shift - 3) << 10) | (mant - 1024)

for scale in range(5 << 10, 25 << 10):
    divided = hf(scale - (4 << 10))
    for coeff in range(-53, 54, 2):
        product = struct.unpack('<f', struct.pack('<f', divided * coeff))[0]
        got, want = hb(product), exact(scale, coeff)
        if got != want:
            raise AssertionError((hex(scale), coeff, hex(got), hex(want)))
print('guarded stage-3 FP32 model: PASS (all normal scale bits and odd coefficients)')
