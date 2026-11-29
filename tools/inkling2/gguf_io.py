"""Minimal GGUF v3 reader and streaming writer (no llama.cpp dependency).

Only what the Inkling 2 converter and verifier need: typed metadata, tensor
infos, memory-mapped tensor data and a writer that streams tensor payloads.
"""

from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable

import numpy as np

# GGUF metadata value types
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
_SCALAR = {UINT8: "B", INT8: "b", UINT16: "H", INT16: "h", UINT32: "I", INT32: "i",
           FLOAT32: "f", BOOL: "?", UINT64: "Q", INT64: "q", FLOAT64: "d"}

# ggml tensor types used here: (name, block elements, block bytes)
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    8: ("Q8_0", 32, 34),
    30: ("BF16", 1, 2),
    40: ("NVFP4", 64, 36),
    # Gufo-only (fork) types for native MXFP8 experts: one E4M3 byte per value,
    # and one UE8M0 exponent byte per 32 values in a separate tensor.
    1000: ("MXFP8_E4M3", 1, 1),
    1001: ("UE8M0", 1, 1),
}
TYPE_ID = {v[0]: k for k, v in GGML_TYPES.items()}

ALIGNMENT = 32


@dataclass
class TensorInfo:
    name: str
    ne: tuple[int, ...]       # ggml order: ne[0] is the innermost (row) length
    ggml_type: int
    offset: int               # relative to the data section
    nbytes: int = 0

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.ggml_type, (str(self.ggml_type),))[0]


def tensor_nbytes(ne: Iterable[int], ggml_type: int) -> int:
    ne = list(ne)
    _, blk, size = GGML_TYPES[ggml_type]
    if ne[0] % blk:
        raise ValueError(f"row length {ne[0]} not a multiple of block {blk}")
    n = size * (ne[0] // blk)
    for d in ne[1:]:
        n *= d
    return n


@dataclass
class GGUFFile:
    path: Path
    version: int
    kv: dict[str, tuple[int, Any, int | None]]  # key -> (type, value, array elem type)
    tensors: dict[str, TensorInfo] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    data_offset: int = 0
    alignment: int = ALIGNMENT
    _mm: mmap.mmap | None = None

    def value(self, key: str, default: Any = None) -> Any:
        return self.kv[key][1] if key in self.kv else default

    def raw(self, name: str) -> np.ndarray:
        """Raw bytes of a tensor as uint8 (memory-mapped, no copy)."""
        t = self.tensors[name]
        if self._mm is None:
            f = open(self.path, "rb")
            self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        start = self.data_offset + t.offset
        if start + t.nbytes > len(self._mm):
            raise EOFError(f"{self.path}: tensor {name} extends past end of file (incomplete download?)")
        return np.frombuffer(self._mm, dtype=np.uint8, count=t.nbytes, offset=start)

    def pread(self, name: str, start: int = 0, nbytes: int | None = None) -> np.ndarray:
        """Bytes [start, start+nbytes) of a tensor via pread (private copy, no mmap RSS)."""
        import os
        t = self.tensors[name]
        if nbytes is None:
            nbytes = t.nbytes - start
        if getattr(self, "_fd", None) is None:
            self._fd = os.open(self.path, os.O_RDONLY)
        off = self.data_offset + t.offset + start
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        got = 0
        while got < nbytes:
            n = os.preadv(self._fd, [mv[got:]], off + got)
            if n <= 0:
                raise EOFError(f"{self.path}: short read in {name} (incomplete file?)")
            got += n
        try:
            os.posix_fadvise(self._fd, off, nbytes, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass
        return np.frombuffer(buf, dtype=np.uint8)

    def slab(self, name: str, index: int) -> np.ndarray:
        """Raw bytes of slice ``index`` along the outermost ggml dimension (e.g. one expert)."""
        t = self.tensors[name]
        per = t.nbytes // t.ne[-1]
        return self.pread(name, index * per, per)

    def array(self, name: str) -> np.ndarray:
        """Tensor as numpy in numpy (row-major) shape = reversed(ne). BF16 is returned as uint16 bits."""
        t = self.tensors[name]
        r = self.raw(name)
        shape = tuple(reversed(t.ne))
        tn = t.type_name
        if tn == "F32":
            return r.view(np.float32).reshape(shape)
        if tn in ("BF16", "F16"):
            return r.view(np.uint16).reshape(shape)
        _, blk, size = GGML_TYPES[t.ggml_type]
        return r.reshape(shape[:-1] + (shape[-1] // blk * size,))


def _read_str(f: BinaryIO) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


def _read_val(f: BinaryIO, t: int):
    if t == STRING:
        return _read_str(f), None
    if t == ARRAY:
        et, n = struct.unpack("<IQ", f.read(12))
        if et == STRING:
            return [_read_str(f) for _ in range(n)], et
        if et == ARRAY:
            raise ValueError("nested arrays unsupported")
        fmt = _SCALAR[et]
        sz = struct.calcsize(fmt)
        vals = list(struct.unpack(f"<{n}{fmt}", f.read(sz * n)))
        return vals, et
    fmt = _SCALAR[t]
    return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0], None


def read_gguf(path: str | Path) -> GGUFFile:
    path = Path(path)
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kv = {}
        for _ in range(n_kv):
            k = _read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            v, et = _read_val(f, t)
            kv[k] = (t, v, et)
        g = GGUFFile(path, version, kv)
        g.alignment = int(g.value("general.alignment", ALIGNMENT))
        for _ in range(n_tensors):
            name = _read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gt, off = struct.unpack("<IQ", f.read(12))
            ti = TensorInfo(name, tuple(ne), gt, off)
            ti.nbytes = tensor_nbytes(ne, gt) if gt in GGML_TYPES else -1
            g.tensors[name] = ti
            g.order.append(name)
        pos = f.tell()
        g.data_offset = (pos + g.alignment - 1) // g.alignment * g.alignment
    return g


# ---------------------------------------------------------------------------
# writer


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_val(t: int, v: Any, et: int | None) -> bytes:
    if t == STRING:
        return _pack_str(v)
    if t == ARRAY:
        assert et is not None
        out = [struct.pack("<IQ", et, len(v))]
        if et == STRING:
            out.extend(_pack_str(s) for s in v)
        else:
            out.append(struct.pack(f"<{len(v)}{_SCALAR[et]}", *v))
        return b"".join(out)
    return struct.pack("<" + _SCALAR[t], v)


@dataclass
class PendingTensor:
    name: str
    ne: tuple[int, ...]
    ggml_type: int
    produce: Callable[[], Iterable[bytes | np.ndarray]]  # yields the payload in order


class GGUFWriter:
    """Collects metadata and lazy tensors, then streams one file.

    Each tensor's ``produce`` callable yields its payload chunks so a tensor
    never needs to be fully materialised in memory.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.kv: list[tuple[str, int, Any, int | None]] = []
        self.tensors: list[PendingTensor] = []

    def add_kv(self, key: str, t: int, v: Any, et: int | None = None):
        self.kv.append((key, t, v, et))

    def add_tensor(self, name: str, ne: Iterable[int], ggml_type: int, produce):
        self.tensors.append(PendingTensor(name, tuple(int(x) for x in ne), ggml_type, produce))

    def write(self, log: Callable[[str], None] | None = None):
        header = [b"GGUF", struct.pack("<IQQ", 3, len(self.tensors), len(self.kv))]
        for k, t, v, et in self.kv:
            header += [_pack_str(k), struct.pack("<I", t), _pack_val(t, v, et)]
        offsets = []
        off = 0
        for pt in self.tensors:
            off = (off + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
            offsets.append(off)
            off += tensor_nbytes(pt.ne, pt.ggml_type)
        for pt, o in zip(self.tensors, offsets):
            header += [_pack_str(pt.name), struct.pack("<I", len(pt.ne)),
                       struct.pack(f"<{len(pt.ne)}Q", *pt.ne), struct.pack("<IQ", pt.ggml_type, o)]
        hb = b"".join(header)
        tmp = self.path.with_suffix(self.path.suffix + ".partial")
        with open(tmp, "wb") as f:
            f.write(hb)
            f.write(b"\0" * ((-len(hb)) % ALIGNMENT))
            base = f.tell()
            for i, (pt, o) in enumerate(zip(self.tensors, offsets)):
                f.write(b"\0" * (base + o - f.tell()))
                want = tensor_nbytes(pt.ne, pt.ggml_type)
                got = 0
                for chunk in pt.produce():
                    b = chunk.tobytes() if isinstance(chunk, np.ndarray) else bytes(chunk)
                    f.write(b)
                    got += len(b)
                if got != want:
                    raise RuntimeError(f"{pt.name}: wrote {got} bytes, expected {want}")
                if log:
                    log(f"[{i + 1}/{len(self.tensors)}] {pt.name} {GGML_TYPES[pt.ggml_type][0]} {pt.ne}")
        tmp.replace(self.path)
