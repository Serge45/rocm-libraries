# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""I-cache-aware kernel placement for gfx1250 code objects (link time, CPU only).

Why: on gfx1250 the same kernel machine code can run up to ~70% slower depending only on where it lands in the code
object.  The SQC instruction cache folds address bits 14..18 into its set index, so a kernel whose hot code (prologue,
main loop -- generated twice, one copy for wave 0 -- and the epilogue path) straddles an unlucky address range
overloads some sets and keeps evicting its own lines.

Model (calibrated once on hardware; no GPU is needed to apply it):
  set(addr) = addr[13:7] ^ (addr[18:14] << 2)   -- 128 sets x 4 ways of 128 B lines
  hot lines of a kernel = prologue + main loop/tail + the code up to the epilogue + the epilogue path, each block
                          extended by one line (the hardware fetches the next line ahead)
  cost = sum over sets of max(0, hot lines in the set - 4)
The kernel's own hot lines dominate, so the cost of a kernel depends only on its start address modulo 512 KiB.

Placement: the objects are linked in their usual order, after a zero-size object holding `.p2align 19` (which makes the
output .text start 512 KiB aligned), and a kernel is moved forward by a multiple of 256 B (< 16 KiB) when that lowers
its weighted cost.  Moving a kernel shifts everything after it, so kernels are planned in address order.  Layout is
predicted from the objects themselves (ld.lld concatenates the .text input sections in command-line order at their
alignment), so no trial link is needed.  Planning is pure Python and takes ~1-2 ms per kernel.
"""

import os
import re
import struct
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

LINE = 128            # I-cache line size in bytes
GRAN = 256            # padding granularity (kernel .text sections are 256 B aligned)
WAYS = 4
TEXT_ALIGN_LOG2 = 19  # the set index uses address bits <= 18
MAX_PAD = 16 * 1024   # the index repeats every 16 KiB of shift, apart from the bit 14..18 fold

# Set of the line with index l (address bits 7..18 = the low 12 bits of the line index).
_SET = [((l & 127) ^ (((l >> 7) & 31) << 2)) & 127 for l in range(4096)]

# (beta, edge path included, weight): beta == 0 without edge workgroups is the most common case.
_VARIANTS = (("B0", False, 10), ("B0", True, 1), ("B1", False, 2))

_NOP_LINE = b"\x00\x00\x80\xbf" * (LINE // 4)   # s_nop 0, the assembler's code alignment fill
_ZERO_LINE = bytes(LINE)


def appliesTo(gfx: str) -> bool:
    """Whether the placement model is valid for this compiler target (gfx1250 and its steppings)."""
    return gfx.split(":")[0].startswith("gfx1250")


class ObjectInfo:
    """What placement needs from one kernel object: .text size/alignment, label offsets and padding lines."""

    __slots__ = ("path", "size", "align", "labels", "padLines")

    def __init__(self, path: str, size: int, align: int, labels: Dict[str, int], padLines: set):
        self.path, self.size, self.align, self.labels, self.padLines = path, size, align, labels, padLines


def readObject(path: str) -> ObjectInfo:
    """Parses an ELF64 little-endian relocatable object (no external tools). Raises ValueError if it cannot."""
    try:
        return _readObject(path)
    except (struct.error, IndexError) as e:
        raise ValueError(f"{path}: malformed ELF object ({e})") from e


def _readObject(path: str) -> ObjectInfo:
    d = Path(path).read_bytes()
    if d[:4] != b"\x7fELF" or d[4] != 2 or d[5] != 1:
        raise ValueError(f"{path}: not an ELF64 little-endian object")
    shoff, = struct.unpack_from("<Q", d, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
    sh = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize) for i in range(shnum)]

    def cstr(off):
        return d[off:d.index(b"\0", off)].decode()

    names = [cstr(sh[shstrndx][4] + s[0]) for s in sh]
    if ".text" not in names:
        raise ValueError(f"{path}: no .text section")
    text = names.index(".text")
    _, _, _, _, toff, tsize, _, _, talign, _ = sh[text]
    labels: Dict[str, int] = {}
    for s in sh:
        if s[1] != 2:      # SHT_SYMTAB
            continue
        _, _, _, _, soff, ssize, slink, _, _, sent = s
        stroff = sh[slink][4]
        for j in range(ssize // sent):
            stName, _, _, stShndx, stValue, _ = struct.unpack_from("<IBBHQQ", d, soff + j * sent)
            if stShndx == text:
                name = cstr(stroff + stName)
                if name.startswith("label_"):
                    labels.setdefault(name, stValue)
    data = d[toff:toff + tsize]
    padLines = {i // LINE for i in range(0, tsize - LINE + 1, LINE) if data[i:i + LINE] in (_NOP_LINE, _ZERO_LINE)}
    return ObjectInfo(path, tsize, max(talign, 1), labels, padLines)


def _epilogue(labels: Dict[str, int], beta: str) -> Optional[str]:
    """Name (without the _NonEdge suffix) of the epilogue block for beta, preferring the GSU1 variant."""
    cands = sorted((a, n[:-len("_NonEdge")]) for n, a in labels.items()
                   if n.startswith(f"label_GW_{beta}_") and n.endswith("_NonEdge") and n + "End" in labels)
    for _, base in cands:
        if base.endswith("_GSU1"):
            return base
    return cands[0][1] if cands else None


def hotBlocks(labels: Dict[str, int], beta: str, edge: bool) -> List[Tuple[int, int]]:
    """[start, end) offsets of the hot code of one kernel, from the TensileLite assembly labels."""
    loop = labels.get("label_openLoopL", labels.get("label_LoopBeginL"))
    summ = min((a for n, a in labels.items() if n.startswith("label_Summation_End")), default=None)
    blocks = [(0, labels.get("label_PrologueEnd", loop)), (loop, summ)]
    if summ is not None:
        gw = [a for n, a in labels.items() if n.startswith("label_GW_") and a >= summ]
        if gw:
            blocks.append((summ, min(gw)))          # code between the loop and the epilogue dispatch
    base = _epilogue(labels, beta)
    if base is not None:
        m = re.fullmatch(r"label_GW_(B\d)_.*_(\w+?)", base)
        head = labels.get(f"label_GW_{m.group(1)}_{m.group(2)}") if m else None
        ne = labels[base + "_NonEdge"]
        blocks.append((head if head is not None and head <= ne else ne, labels[base + "_NonEdgeEnd"]))
        if edge:
            blocks.append((labels.get(base + "_Then"), labels.get(base + "_Else")))
    return [(s, e) for s, e in blocks if s is not None and e is not None and e > s]


def _hotLines(blocks, padLines) -> set:
    lines = set()
    for s, e in blocks:
        lines.update(range(s // LINE, (e - 1) // LINE + 2))     # +1: next-line prefetch
    return lines - padLines


class _KernelModel:
    """Hot lines of one kernel, with the lines shared by all variants counted once."""

    def __init__(self, info: ObjectInfo):
        sets = [(_hotLines(hotBlocks(info.labels, b, e), info.padLines), w) for b, e, w in _VARIANTS]
        common = set.intersection(*[s for s, _ in sets])
        self.common = sorted(common)
        self.extras = [(sorted(s - common), w) for s, w in sets]

    def cost(self, startAddr: int) -> int:
        base = startAddr // LINE
        occ = [0] * 128
        for l in self.common:
            occ[_SET[(l + base) & 4095]] += 1
        total = 0
        for extra, w in self.extras:
            o = occ[:]
            for l in extra:
                o[_SET[(l + base) & 4095]] += 1
            total += w * sum(c - WAYS for c in o if c > WAYS)
        return total


def _alignUp(x: int, a: int) -> int:
    return -(-x // a) * a


def planPadding(objects: Sequence[ObjectInfo], maxPad: int = MAX_PAD) -> Dict[str, int]:
    """Bytes of padding to insert before each object (only non-zero entries); objects are in link order and the output
    .text starts 512 KiB aligned."""
    pos, pads = 0, {}
    for info in objects:
        start0 = _alignUp(pos, info.align)
        model = _KernelModel(info)
        best, bestCost = 0, model.cost(start0)
        if bestCost:
            for pad in range(GRAN, maxPad, GRAN):
                c = model.cost(_alignUp(start0 + pad, info.align))
                if c < bestCost:                  # strict: the smallest pad wins ties
                    best, bestCost = pad, c
                    if c == 0:
                        break
        if best:
            pads[info.path] = best
            start0 = _alignUp(start0 + best, info.align)
        pos = start0 + info.size
    return pads


_helperLock = threading.Lock()


def _codeObjectVersion(objFile: str) -> int:
    """Code object version of an AMDGPU object, from EI_ABIVERSION (v4 = 2, v5 = 3, v6 = 4)."""
    with open(objFile, "rb") as f:
        ident = f.read(9)
    return ident[8] + 2


def _helperObjects(clangPath: str, gfx: str, coVersion: int, outDir: Path) -> Tuple[str, str]:
    """Zero-size `.p2align 19` object and a 256 B padding object for gfx (assembled once per directory); they must
    carry the same code object version as the kernels or ld.lld rejects the link."""
    tag = re.sub(r"\W", "_", gfx) + f"_v{coVersion}"
    objs = []
    with _helperLock:
        for name, body in (("align", f".p2align {TEXT_ALIGN_LOG2}\n"), ("pad", f".p2align 8\n.skip {GRAN}, 0\n")):
            obj = outDir / f"icache_placement_{name}_{tag}.o"
            if not obj.exists():
                # Unique temporaries + atomic rename: another build may be filling the same directory.
                uniq = f".{os.getpid()}.{threading.get_ident()}"
                src = obj.with_name(obj.stem + uniq + ".s")
                tmp = obj.with_name(obj.stem + uniq + ".o")
                src.write_text(f'.amdgcn_target "amdgcn-amd-amdhsa--{gfx}"\n.text\n{body}')
                subprocess.run([str(clangPath), "-x", "assembler", "--target=amdgcn-amd-amdhsa", f"-mcpu={gfx}",
                                f"-mcode-object-version={coVersion}", "-c", str(src), "-o", str(tmp)],
                               check=True, capture_output=True)
                os.replace(tmp, obj)
                src.unlink()
            objs.append(str(obj))
    return objs[0], objs[1]


def placeObjects(clangPath: str, gfx: str, objFiles: List[str], workDir: Path) -> Tuple[List[str], int, int]:
    """Returns (link order with the alignment and padding objects inserted, padded kernel count, padding bytes)."""
    infos = [readObject(o) for o in objFiles]
    pads = planPadding(infos)
    if not pads:
        return list(objFiles), 0, 0
    alignObj, padObj = _helperObjects(clangPath, gfx, _codeObjectVersion(objFiles[0]), Path(workDir))
    order = [alignObj]
    for o in objFiles:
        # The padding object has no symbols, so listing it repeatedly is legal.
        order += [padObj] * (pads.get(o, 0) // GRAN) + [o]
    return order, len(pads), sum(pads.values())
