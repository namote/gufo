#!/usr/bin/env python3
"""Compare the gfx1151 device code of two HIP binaries kernel by kernel.

Unlike a whole-object comparison, the result does not depend on how kernels
are bundled into translation units or code objects: for every gfx1151 code
object in the `.hip_fatbin` section of each binary (debug info stripped), it
hashes each function symbol's bytes in `.text` and each kernel descriptor
(`.kd`, with its code-entry offset, bytes 16..24, masked), and compares the
multisets of hashes per symbol name.

Use it to show that a change leaves a model's device code unchanged (for
example, host-only route changes), or to list exactly which kernels a change
adds, removes or recompiles.

Usage (inside the pinned ROCm container, where the toolchain is in /nix):

    python3 -I tools/prof/kerncmp.py A B [--prefix SUBSTR]

A and B are executables or libraries with an embedded `.hip_fatbin`, for
example two builds' `gufo` binaries. `--prefix` only counts the symbols whose
name contains SUBSTR. The tools come from `$LLVM_BIN` (llvm-objcopy and
clang-offload-bundler), else the first `/nix/store/*-rocm-toolchain/bin`.

Output: one line per symbol present in only one binary (`ONLY A`, `ONLY B`)
or whose bytes differ (`DIFF`), then
`RESULT IDENTICAL` or `RESULT <n> only-A, <n> only-B, <n> differ`.
Exit status 0 means the selected symbols match. Status 1 indicates changed
symbols and calls for an F32 quality and speed comparison. Neither outcome
scores the candidate's numerical quality.
"""

import collections
import hashlib
import os
import struct
import subprocess
import sys
import tempfile

TARGET = "hipv4-amdgcn-amd-amdhsa--gfx1151"


def _tool_dir():
    if os.environ.get("LLVM_BIN"):
        return os.environ["LLVM_BIN"]
    found = sorted(p for p in os.listdir("/nix/store") if p.endswith("-rocm-toolchain"))
    if not found:
        sys.exit("kerncmp: set LLVM_BIN (no /nix/store/*-rocm-toolchain)")
    return "/nix/store/%s/bin" % found[0]


BIN = _tool_dir()
OBJCOPY = BIN + "/llvm-objcopy"
BUNDLER = BIN + "/clang-offload-bundler"


def section_headers(data):
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    hdrs = [struct.unpack_from("<IIQQQQII", data, shoff + i * shentsize) for i in range(shnum)]
    return hdrs, hdrs[shstrndx][4]


def section_name(data, strtab, name):
    return data[strtab + name:data.index(b"\0", strtab + name)].decode()


def sections(data):
    """{name: content} of an ELF64 file (NOBITS sections are empty)."""
    assert data[:4] == b"\x7fELF" and data[4] == 2, "not an ELF64 file"
    hdrs, strtab = section_headers(data)
    return {section_name(data, strtab, h[0]): (b"" if h[1] == 8 else data[h[4]:h[4] + h[5]])
            for h in hdrs}


def strip(data):
    with tempfile.TemporaryDirectory() as d:
        src, dst = d + "/in", d + "/out"
        with open(src, "wb") as f:
            f.write(data)
        subprocess.run([OBJCOPY, "--strip-debug", src, dst], check=True)
        with open(dst, "rb") as f:
            return f.read()


def code_objects(fatbin):
    """gfx1151 code objects of the compressed (CCOB v3, zstd) bundles."""
    objs = []
    pos = 0
    while True:
        i = fatbin.find(b"CCOB", pos)
        if i < 0:
            break
        pos = i + 1
        version, _ = struct.unpack_from("<HH", fatbin, i + 4)
        if version != 3:
            continue
        total, = struct.unpack_from("<Q", fatbin, i + 8)
        if fatbin[i + 32:i + 36] != b"\x28\xb5\x2f\xfd" or i + total > len(fatbin):
            continue
        with tempfile.TemporaryDirectory() as d:
            with open(d + "/in", "wb") as f:
                f.write(fatbin[i:i + total])
            r = subprocess.run([BUNDLER, "--type=o", "--unbundle", "--input=" + d + "/in",
                                "--output=" + d + "/out", "--targets=" + TARGET],
                               capture_output=True)
            if r.returncode != 0:
                raise ValueError(f"bundler failed at offset {i}: {r.stderr.decode()[:200]}")
            with open(d + "/out", "rb") as f:
                objs.append(f.read())
        pos = i + total
    return objs


def symbols(data):
    """(name, section, bytes) of every sized, defined symbol."""
    hdrs, strtab = section_headers(data)
    out = []
    for _, typ, _, _, off, size, link, _ in hdrs:
        if typ != 2:  # SHT_SYMTAB
            continue
        names = hdrs[link][4]
        for k in range(size // 24):
            st_name, _, _, st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", data, off + 24 * k)
            if not st_shndx or st_shndx >= len(hdrs) or not st_size:
                continue
            name = data[names + st_name:data.index(b"\0", names + st_name)].decode()
            sh = hdrs[st_shndx]
            start = sh[4] + (st_value - sh[3])
            body = data[start:start + st_size] if sh[1] != 8 else b"\0" * st_size
            out.append((name, section_name(data, strtab, sh[0]), body))
    return out


def collect(path):
    with open(path, "rb") as f:
        fatbin = sections(strip(f.read())).get(".hip_fatbin")
    if fatbin is None:
        sys.exit("kerncmp: %s has no .hip_fatbin" % path)
    objs = code_objects(fatbin)
    table = collections.defaultdict(list)
    for obj in objs:
        for name, sec, body in symbols(strip(obj)):
            if name.startswith("__hip_cuid_"):
                continue  # per-translation-unit identity marker
            digest = hashlib.sha256(body if not name.endswith(".kd")
                                    else body[:16] + b"\0" * 8 + body[24:]).hexdigest()[:16]
            if name.startswith("__cxa_"):
                # One runtime stub per code object: compare the set.
                table[(name, sec)] = sorted(set(table[(name, sec)]) | {digest})
                continue
            table[(name, sec)].append("%s:%d" % (digest, len(body)))
    return len(objs), {k: sorted(v) for k, v in table.items()}


def main(argv):
    if len(argv) not in (3, 5) or (len(argv) == 5 and argv[3] != "--prefix"):
        sys.exit(__doc__)
    prefix = argv[4] if len(argv) == 5 else ""
    na, ta = collect(argv[1])
    nb, tb = collect(argv[2])
    keys = sorted(k for k in set(ta) | set(tb) if prefix in k[0])
    if not na or not nb or not keys:
        sys.exit("kerncmp: no comparable code objects or matching symbols")
    print("code objects: %d / %d" % (na, nb))
    print("symbols: %d / %d (%d matching prefix %r)" % (len(ta), len(tb), len(keys), prefix))
    only_a = [k for k in keys if k not in tb]
    only_b = [k for k in keys if k not in ta]
    diff = [k for k in keys if k in ta and k in tb and ta[k] != tb[k]]
    for k in only_a:
        print("ONLY A", k)
    for k in only_b:
        print("ONLY B", k)
    for k in diff:
        print("DIFF", k, ta[k], tb[k])
    same = not (only_a or only_b or diff)
    print("RESULT", "IDENTICAL" if same else
          "%d only-A, %d only-B, %d differ" % (len(only_a), len(only_b), len(diff)))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
