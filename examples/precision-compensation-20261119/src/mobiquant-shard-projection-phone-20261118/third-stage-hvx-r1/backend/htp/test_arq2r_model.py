"""Independent FP32/FP16 endpoint comparison, host-side diagnostic."""
import math
import random
import struct

def h(bits): return struct.unpack('<e',struct.pack('<H',bits))[0]
def hb(value):
    try: return struct.unpack('<H',struct.pack('<e',value))[0]
    except OverflowError: return 0xfc00 if value<0 else 0x7c00
def f(value): return struct.unpack('<f',struct.pack('<f',value))[0]
def ref(s,b,c1,c2,stage):
    d=h(s); base=h(hb(f(d*(b-2))))
    if stage==0:return hb(base)
    e1=f(f(abs(d)/2)*f(c1-1.5)) if d != 0 else 0.0; v=f(base+e1)
    if stage==2: v=f(v+(f(f(abs(d)/4)*f(c2-1.5)) if d != 0 else 0.0))
    return hb(v)
def kernel(s,b,c1,c2,stage):
    mag=s&0x7fff; exp=mag>>10; frac=mag&1023; q=b-2; neg=s>>15
    if stage==0:
        sign=(s&0x8000)^(0x8000 if q<0 else 0)
        if q==0:mag=0
        elif q==-2:
            if mag<0x400:mag*=2
            elif mag>=0x7800:mag=0x7c00
            else:mag+=0x400
        return sign|mag
    if not mag:return 0
    if q==-2 and mag>=0x7800:return (0 if neg else 0x8000)|0x7c00
    units=(1024+frac)<<(exp-1) if exp else frac
    coeff=8*(-q if neg else q)+4*c1-6+(2*c2-3 if stage==2 else 0)
    val=units*coeff; sign=0x8000 if val<0 else 0; val=abs(val)
    shift=max(3,val.bit_length()-11); mant=val>>shift
    rem=val&((1<<shift)-1); mid=1<<(shift-1)
    if rem>mid or (rem==mid and mant&1):mant+=1
    if mant>=2048:mant>>=1; shift+=1
    if shift==3 and mant<1024:return sign|mant
    exponent=shift-2
    if exponent>=31:return sign|0x7c00
    return sign|(exponent<<10)|(mant-1024)

scales=list(range(0,4096))+list(range(0x7400,0x7c00))+[0x8000,0x8001,0x83ff,0x8400,0xf7ff,0xf800,0xfbff]
random.seed(42); scales += [random.randrange(0x7c00)|(random.randrange(2)<<15) for _ in range(3000)]
for s in scales:
    for b in range(4):
        for c1 in range(4):
            for c2 in range(4):
                for stage in (0,1,2):
                    a,e=kernel(s,b,c1,c2,stage),ref(s,b,c1,c2,stage)
                    assert a==e,(hex(s),b,c1,c2,stage,hex(a),hex(e))
for sign in (0,1):
    for b in range(4):
        for c1 in range(4):
            for c2 in range(4):
                q=(b-2)*8
                bytemask=255 if sign else 0
                q=(((q&255)^bytemask)-bytemask)&255
                for stage in (1,2):
                    v=(q+4*c1-6+(2*c2-3 if stage==2 else 0))&255
                    got=v-256 if v>=128 else v
                    expected=8*((2-b) if sign else (b-2))+4*c1-6+(2*c2-3 if stage==2 else 0)
                    assert got==expected
print('ARQ2R stage0/selected FP32/FP16 and byte-domain coefficient parity: PASS')
