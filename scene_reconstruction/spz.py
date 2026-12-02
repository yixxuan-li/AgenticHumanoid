"""Decode degree-zero Atlas SPZ v2 assets."""
import gzip
import struct

import numpy as np


def decode_v2(path):
    raw = gzip.decompress(path.read_bytes())
    magic, version, count, degree, fractional, flags, _ = struct.unpack_from("<IIIBBBB", raw)
    if magic != 0x5053474e or version != 2 or degree != 0:
        raise ValueError("This converter requires SPZ v2 with SH degree zero; never discard higher SH bands")
    if len(raw) != 16+count*19:
        raise ValueError("Unexpected SPZ payload length")
    offset = 16
    def read(columns):
        nonlocal offset
        result = np.frombuffer(raw, np.uint8, count*columns, offset).reshape(count, columns)
        offset += count*columns
        return result
    packed = read(9).reshape(count, 3, 3).astype(np.int32)
    fixed = packed[:, :, 0] | (packed[:, :, 1] << 8) | (packed[:, :, 2] << 16)
    fixed = (fixed ^ 0x800000)-0x800000
    positions = fixed.astype(np.float32)/2**fractional
    alpha = read(1).astype(np.float32)/255.
    dc = (read(3).astype(np.float32)/255.-.5)/.15
    scales = read(3).astype(np.float32)/16.-10.
    xyz = read(3).astype(np.float32)/127.5-1.
    quat = np.c_[xyz, np.sqrt(np.maximum(0., 1.-(xyz*xyz).sum(axis=1)))]
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    return positions, alpha, dc, scales, quat, dict(version=version, count=count, sh_degree=degree,
                                                   fractional_bits=fractional, flags=flags)
