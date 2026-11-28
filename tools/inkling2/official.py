"""Read the official Inkling 2 Mini safetensors without mapping them.

Tensors are read with ``os.pread`` into private buffers, so a reference run
or a conversion touches the 19.5 GB file without growing the process RSS by
the file size. Page-cache pages are dropped again with ``posix_fadvise``.

The expert dequantization follows transformers 5.24.1
``core_model_loading.Inkling2LoopDequantizeExperts`` (see FORMAT.md):

* NVFP4: ``w = (e2m1(nibble) * f32(e4m3 block scale)) * f32(amax[e] / denom)``
  with the even column in the low nibble, one scale per 16 columns.
* MXFP8: ``w = f32(e4m3) * 2**(ue8m0 - 127)``, one scale per 32 columns.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OFFICIAL_DIR = Path.home() / "projects/models/llm/inkling-2-mini-official"

_ST_DTYPES = {
    "BF16": (np.uint16, 2),
    "F32": (np.float32, 4),
    "F16": (np.float16, 2),
    "U8": (np.uint8, 1),
    "F8_E4M3": (np.uint8, 1),
}


def e4m3_table() -> np.ndarray:
    """float8_e4m3fn code -> float32 (NaN for 0x7F/0xFF)."""
    codes = np.arange(256, dtype=np.uint32)
    exp = (codes >> 3) & 0xF
    man = (codes & 7).astype(np.float64)
    mag = np.where(exp == 0, man * 2.0 ** -9, (1 + man / 8) * 2.0 ** (exp.astype(np.float64) - 7))
    val = np.where(codes & 0x80, -mag, mag)
    val[(codes & 0x7F) == 0x7F] = np.nan
    return val.astype(np.float32)


E4M3 = e4m3_table()
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
# byte -> (low nibble value, high nibble value)
_BYTE_TO_PAIR = np.stack([E2M1[np.arange(256) & 15], E2M1[np.arange(256) >> 4]], axis=-1).astype(np.float32)


@dataclass
class STensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int  # absolute file offset
    nbytes: int


class SafeTensorsFile:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.fd = os.open(self.path, os.O_RDONLY)
        (n,) = struct.unpack("<Q", os.pread(self.fd, 8, 0))
        header = json.loads(os.pread(self.fd, n, 8))
        self.metadata = header.pop("__metadata__", {})
        base = 8 + n
        self.tensors: dict[str, STensor] = {}
        for k, v in header.items():
            a, b = v["data_offsets"]
            self.tensors[k] = STensor(k, v["dtype"], tuple(v["shape"]), base + a, b - a)

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def info(self, name: str) -> STensor:
        return self.tensors[name]

    def read_bytes(self, start: int, nbytes: int) -> np.ndarray:
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        got = 0
        while got < nbytes:
            n = os.preadv(self.fd, [mv[got:]], start + got)
            if n <= 0:
                raise EOFError(f"{self.path}: short read at {start + got}")
            got += n
        try:
            os.posix_fadvise(self.fd, start, nbytes, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass
        return np.frombuffer(buf, dtype=np.uint8)

    def raw(self, name: str) -> np.ndarray:
        """Raw stored bytes reshaped to the stored shape and numpy dtype (BF16 as uint16 bits)."""
        t = self.tensors[name]
        npdt, _ = _ST_DTYPES[t.dtype]
        return self.read_bytes(t.start, t.nbytes).view(npdt).reshape(t.shape)

    def raw_rows(self, name: str, index: int) -> np.ndarray:
        """Raw bytes of ``tensor[index]`` (first-axis slice) without reading the rest."""
        t = self.tensors[name]
        npdt, sz = _ST_DTYPES[t.dtype]
        inner = int(np.prod(t.shape[1:])) * sz
        return self.read_bytes(t.start + index * inner, inner).view(npdt).reshape(t.shape[1:])

    def float32(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        a = self.raw(name)
        if t.dtype == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        if t.dtype == "F32":
            return a
        raise TypeError(f"{name}: {t.dtype} is not a float tensor")


def bf16_bits_to_f32(a: np.ndarray) -> np.ndarray:
    return (a.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bits(a: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> bf16 bits (same as torch and gguf-py)."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    nan = np.isnan(a)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    r[nan] = ((u[nan] >> 16) | 0x40).astype(np.uint16)
    return r


class OfficialModel:
    """Official checkpoint: text+vision safetensors and the MTP drafter."""

    def __init__(self, directory: str | Path = OFFICIAL_DIR):
        self.dir = Path(directory)
        self.main = SafeTensorsFile(self.dir / "model-00001-of-00001.safetensors")
        self.mtp = SafeTensorsFile(self.dir / "mtp.safetensors") if (self.dir / "mtp.safetensors").exists() else None
        self.config = json.loads((self.dir / "config.json").read_text())
        self.quant = json.loads((self.dir / "hf_quant_config.json").read_text())
        self.groups = {}
        for g in self.quant["model"]["parameter_groups"]:
            for t in g["tensors"]:
                self.groups[t] = g

    def expert_scheme(self, layer: int) -> str:
        g = self.groups[f"model.llm.layers.{layer}.mlp.experts.w13_weight"]
        return {"nvfp4_nearest": "nvfp4", "mxfp8_nearest": "mxfp8"}[g["weight_transform"]]

    def expert_factor(self, layer: int, which: str, cast=None) -> np.ndarray:
        """NVFP4 per-expert F32 factor fl32(fl32(amax) / fl32(denominator)), shape [n_experts].

        ``cast`` (a torch dtype) first rounds amax to that dtype, which is what
        transformers' loader does for a bf16 model (the denominator 2688 is
        exact in bf16 and is not cast here).
        """
        p = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
        amax = self.main.raw(p + "_amax").astype(np.float32)
        if cast is not None:
            import torch
            amax = torch.from_numpy(amax.copy()).to(cast).float().numpy()
        den = self.main.raw(p + "_outer_scale_denominator").astype(np.float32)
        return (amax / den[0]).astype(np.float32)

    def dequant_expert(self, layer: int, which: str, expert: int, factor: np.ndarray | None = None) -> np.ndarray:
        """Official dequantized expert weight in float32, checkpoint row order.

        ``which`` is ``w13`` (rows interleaved: even = gate, odd = up) or ``w2``.
        """
        p = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
        q = self.main.raw_rows(p, expert)
        s = self.main.raw_rows(p + "_scale", expert)
        if self.expert_scheme(layer) == "nvfp4":
            if factor is None:
                factor = self.expert_factor(layer, which)
            rows, half = q.shape
            vals = _BYTE_TO_PAIR[q].reshape(rows, s.shape[1], 16)
            vals = vals * E4M3[s][..., None]
            vals = vals * factor[expert]
            return vals.reshape(rows, half * 2)
        vals = E4M3[q].reshape(q.shape[0], s.shape[1], 32)
        scale = np.ldexp(np.float32(1.0), s.astype(np.int32) - 127).astype(np.float32)
        return (vals * scale[..., None]).reshape(q.shape)
