"""Independent Q2-residual plane and binary16 arithmetic checks; host Python 3."""
import math
import random
import struct


def half(bits):
    return struct.unpack('<e', struct.pack('<H', bits))[0]


def rounded(value):
    try:
        return struct.unpack('<H', struct.pack('<e', value))[0]
    except OverflowError:
        return 0xfc00 if value < 0 else 0x7c00


def product(bits, coefficient):
    sign = (bits >> 15) ^ (coefficient < 0)
    exp, frac = (bits >> 10) & 31, bits & 1023
    value = ((1024 + frac) if exp else frac) * abs(coefficient)
    if exp:
        value <<= exp - 1
    if not value:
        return sign << 15
    if value < 1024:
        return (sign << 15) | value
    shift = value.bit_length() - 11
    mantissa = value >> shift
    if shift:
        rem = value & ((1 << shift) - 1)
        midpoint = 1 << (shift - 1)
        mantissa += rem > midpoint or (rem == midpoint and mantissa & 1)
    if mantissa == 2048:
        mantissa >>= 1
        shift += 1
    if shift + 1 >= 31:
        return (sign << 15) | 0x7c00
    return (sign << 15) | ((shift + 1) << 10) | (mantissa - 1024)


def main():
    rng = random.Random(24)
    # A staged plane byte contains four pairs; bit 2*j belongs to the
    # lower nibble, bit 2*j+1 to the upper nibble. Model each lane directly,
    # independent of the subsequent bijective HMX shuffle.
    planes = [bytes(rng.randrange(256) for _ in range(128)) for _ in range(4)]
    for lane in range(128):
        for j in range(4):
            for side in range(2):
                bits = [(planes[p][lane] >> (2*j + side)) & 1 for p in range(4)]
                rp = bits[0] | bits[1] << 1
                q = bits[2] | bits[3] << 1
                nibble = sum(bit << p for p, bit in enumerate(bits))
                assert 2 * (nibble - 8) - 3 == 8*q + 2*rp - 19
    # All finite half scales and all sixteen possible odd coefficients.
    for bits in range(65536):
        if (bits >> 10) & 31 == 31:
            continue
        for coefficient in range(-19, 12, 2):
            assert product(bits, coefficient) == rounded(half(bits) * coefficient), (bits, coefficient)
    print('residual plane coefficients and finite binary16 products: PASS')


if __name__ == '__main__':
    main()
