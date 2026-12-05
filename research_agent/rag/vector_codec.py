"""Versioned search-vector representations; never encode source evidence here."""
import math
import struct

FLOAT32='float32/1'
INT8='symmetric_int8/1'
HEADER=struct.Struct('<4sfH')


def quantize(raw):
    if not raw or len(raw)%4:raise ValueError('Invalid float32 vector')
    values=struct.unpack(f'<{len(raw)//4}f',raw)
    if len(values)>65535 or any(not math.isfinite(v) for v in values):raise ValueError('Invalid vector dimensions or values')
    maximum=max(abs(v) for v in values)
    scale=maximum/127 if maximum else 1.0
    # Persist the exact scale used for encoding, including float32 rounding.
    scale=struct.unpack('<f',struct.pack('<f',scale))[0]
    if scale<=0 or not math.isfinite(scale):raise ValueError('Unrepresentable vector scale')
    integers=[max(-127,min(127,round(v/scale))) for v in values]
    blob=HEADER.pack(b'QI1\0',scale,len(values))+struct.pack(f'<{len(values)}b',*integers)
    error=max(abs(v-q*scale) for v,q in zip(values,integers))
    return blob,error


def components(blob,codec=FLOAT32):
    if codec==FLOAT32:
        if not blob or len(blob)%4:raise ValueError('Invalid float32 vector')
        return 1.0,struct.unpack(f'<{len(blob)//4}f',blob)
    if codec!=INT8:raise ValueError('Unsupported vector codec')
    if len(blob)<HEADER.size:raise ValueError('Truncated quantized vector')
    magic,scale,dimensions=HEADER.unpack_from(blob)
    if magic!=b'QI1\0' or dimensions<1 or len(blob)!=HEADER.size+dimensions or not math.isfinite(scale) or scale<=0:
        raise ValueError('Invalid quantized vector header')
    values=struct.unpack_from(f'<{dimensions}b',blob,HEADER.size)
    if -128 in values:raise ValueError('Invalid quantized vector value')
    return scale,values


def dot(blob,query,codec=FLOAT32):
    scale,values=components(blob,codec)
    if len(values)!=len(query):raise ValueError('Vector dimensions changed')
    return scale*sum(a*b for a,b in zip(values,query))
