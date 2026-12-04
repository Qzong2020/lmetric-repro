"""Independent standard Zstandard frames using the installed libzstd."""
import ctypes as c
import ctypes.util
_lib = c.CDLL(ctypes.util.find_library('zstd'))
_size = c.c_size_t
for name, args, result in [
    ('ZSTD_compressBound', [_size], _size),
    ('ZSTD_createCCtx', [], c.c_void_p),
    ('ZSTD_freeCCtx', [c.c_void_p], _size),
    ('ZSTD_CCtx_setParameter', [c.c_void_p, c.c_int, c.c_int], _size),
    ('ZSTD_compress2', [c.c_void_p, c.c_void_p, _size, c.c_void_p, _size], _size),
    ('ZSTD_compress', [c.c_void_p, _size, c.c_void_p, _size, c.c_int], _size),
    ('ZSTD_decompress', [c.c_void_p, _size, c.c_void_p, _size], _size),
    ('ZSTD_isError', [_size], c.c_uint),
    ('ZSTD_getErrorName', [_size], c.c_char_p),
]:
    f = getattr(_lib, name); f.argtypes = args; f.restype = result

def checked(n):
    if _lib.ZSTD_isError(n):
        raise ValueError(_lib.ZSTD_getErrorName(n).decode())
    return n

def compress(raw, level=9):
    dest = c.create_string_buffer(_lib.ZSTD_compressBound(len(raw)))
    ctx = _lib.ZSTD_createCCtx()
    if not ctx: raise MemoryError('Zstandard context')
    try:
        checked(_lib.ZSTD_CCtx_setParameter(ctx, 100, level))
        checked(_lib.ZSTD_CCtx_setParameter(ctx, 201, 1))  # content checksum
        n = checked(_lib.ZSTD_compress2(ctx, dest, len(dest), raw, len(raw)))
        return dest.raw[:n]
    finally:
        _lib.ZSTD_freeCCtx(ctx)

def decompress(raw, size):
    dest = c.create_string_buffer(size)
    n = checked(_lib.ZSTD_decompress(dest, size, raw, len(raw)))
    if n != size:
        raise ValueError(('Zstandard frame size mismatch', n, size))
    return dest.raw[:n]
