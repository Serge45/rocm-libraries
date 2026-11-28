# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for tensilelite.Toolchain.ICachePlacement (gfx1250 I-cache-aware kernel placement)."""
import shutil
import subprocess
from pathlib import Path

import pytest

import tensilelite.Toolchain.Assembly as A
import tensilelite.Toolchain.ICachePlacement as P
from tensilelite.Common.GlobalParameters import globalParameters

pytestmark = pytest.mark.unit

# Label layout of a real gfx1250 MXF4 kernel (MT256x320x256): 12.7 KB prologue, 29.9 KB main loop + tail, the
# B0 GSU1 epilogue at +0x17b00.  At kernel address 0x3a6300 this kernel measured 1604 us vs 947 us at 0x386300.
_LABELS = {
    "label_openLoopL": 0x31C4,
    "label_LoopBeginL": 0x31D0,
    "label_Summation_End_0": 0xA684,
    "label_GW_B0_MB": 0xA950,
    "label_GW_B0_FD0_VW16_MB_NonEdge": 0xA9A8,
    "label_GW_B0_FD0_VW16_MB_NonEdgeEnd": 0xBE40,
    "label_GW_B0_GSU1": 0x17B00,
    "label_GW_B0_FD0_VW16_GSU1_NonEdge": 0x17B88,
    "label_GW_B0_FD0_VW16_GSU1_NonEdgeEnd": 0x1AD20,
    "label_GW_B0_FD0_VW16_GSU1_Then": 0x1AD20,
    "label_GW_B0_FD0_VW16_GSU1_Else": 0x1E78C,
    "label_GW_B1_GSU1": 0x2E7CC,
    "label_GW_B1_FD0_VW16_GSU1_NonEdge": 0x2E854,
    "label_GW_B1_FD0_VW16_GSU1_NonEdgeEnd": 0x34848,
}
_SIZE = 0x53D5C
# The measured case: beta == 0 and no edge workgroups, so only the B0 GSU1 NonEdge epilogue is hot.
_LABELS_B0 = {n: a for n, a in _LABELS.items() if "B1" not in n and not n.endswith(("_Then", "_Else"))}


def _kernel(path="k.o", labels=_LABELS_B0, size=_SIZE):
    return P.ObjectInfo(path, size, 256, dict(labels), set())


def _filler(size, path="filler.o"):
    return P.ObjectInfo(path, size, 256, {}, set())


def test_applies_only_to_gfx1250():
    assert P.appliesTo("gfx1250")
    assert P.appliesTo("gfx1250:xnack-")
    assert not P.appliesTo("gfx942")
    assert not P.appliesTo("gfx1201")


def test_hot_blocks_follow_the_tensilelite_labels():
    blocks = P.hotBlocks(_LABELS, "B0", edge=False)
    assert blocks == [(0, 0x31C4), (0x31C4, 0xA684), (0xA684, 0xA950), (0x17B00, 0x1AD20)]
    assert P.hotBlocks(_LABELS, "B0", edge=True)[-1] == (0x1AD20, 0x1E78C)
    assert P.hotBlocks(_LABELS, "B1", edge=False)[-1] == (0x2E7CC, 0x34848)


def test_hot_blocks_prefer_the_gsu1_epilogue():
    # The MB epilogue comes first in the kernel; the GSU1 one is the common path.
    assert P.hotBlocks(_LABELS, "B0", edge=False)[-1][0] == 0x17B00


def test_object_without_kernel_labels_has_no_hot_code():
    assert P.hotBlocks({}, "B0", edge=True) == []
    assert P._KernelModel(_filler(4096)).cost(0x26300) == 0


@pytest.mark.parametrize("start, slow", [(0x3A6300, True), (0x366300, True), (0x386300, False), (0x3AA300, False)])
def test_cost_matches_the_measured_fast_and_slow_addresses(start, slow):
    assert (P._KernelModel(_kernel()).cost(start) > 0) == slow


def test_cost_depends_only_on_the_address_modulo_512k():
    m = P._KernelModel(_kernel())
    assert m.cost(0x3A6300) == m.cost(0x3A6300 + (1 << 19)) == m.cost(0x3A6300 - (3 << 19))


def test_plan_pads_a_kernel_at_a_slow_address():
    pads = P.planPadding([_filler(0x26300), _kernel()])
    assert list(pads) == ["k.o"]
    pad = pads["k.o"]
    assert pad % P.GRAN == 0 and 0 < pad < P.MAX_PAD
    assert P._KernelModel(_kernel()).cost(0x26300 + pad) == 0


def test_plan_leaves_fast_kernels_alone():
    assert P.planPadding([_filler(0x6300), _kernel()]) == {}


def test_plan_accounts_for_padding_inserted_earlier():
    # Without the first kernel's padding the second one would sit at the same slow address modulo 512 KiB.
    first = P.planPadding([_filler(0x26300), _kernel("a.o")])["a.o"]
    objs = [_filler(0x26300), _kernel("a.o"), _filler(0x80000 - _SIZE - first, "f2.o"), _kernel("b.o")]
    pads = P.planPadding(objs)
    pos, model = 0, P._KernelModel(_kernel())
    for o in objs:
        pos = -(-pos // o.align) * o.align + pads.get(o.path, 0)
        if o.labels:
            assert model.cost(pos) == 0
        pos += o.size


def test_plan_respects_larger_object_alignment():
    k = P.ObjectInfo("k.o", _SIZE, 4096, dict(_LABELS_B0), set())
    pads = P.planPadding([_filler(0x26300), k])
    start = -(-(0x26300 + pads.get("k.o", 0)) // 4096) * 4096
    assert P._KernelModel(k).cost(start) <= P._KernelModel(k).cost(-(-0x26300 // 4096) * 4096)


def test_padding_lines_are_not_hot():
    pad = set(range(0x17B00 // P.LINE, 0x1AD20 // P.LINE))
    with_pad = P._KernelModel(P.ObjectInfo("k.o", _SIZE, 256, dict(_LABELS_B0), pad))
    hot = lambda m: len(m.common) + len(m.extras[0][0])          # lines of the main (B0 NonEdge) variant
    assert hot(with_pad) == hot(P._KernelModel(_kernel())) - len(pad)


class _RecordingLinker:
    path = "clang"

    def __init__(self):
        self.calls = []

    def __call__(self, objFiles, coFileRaw, threads=None):
        self.calls.append(list(objFiles))
        Path(coFileRaw).write_text("raw")


class _StubBundler:
    def compress(self, raw, co, gfx):
        Path(co).write_text("co")


def _link(tmp_path, gfx):
    linker = _RecordingLinker()
    A._linkAndBundle(linker, _StubBundler(), True, 1, (["a.o", "b.o"], tmp_path / "x.co.raw", tmp_path / "x.co", gfx))
    return linker.calls[0]


def test_link_uses_the_placed_order_on_gfx1250(tmp_path, monkeypatch):
    monkeypatch.setitem(globalParameters, "ICacheAwarePlacement", True)
    monkeypatch.setattr(P, "placeObjects", lambda clang, gfx, objs, d: (["align.o", *objs, "pad.o"], 1, 256))
    assert _link(tmp_path, "gfx1250") == ["align.o", "a.o", "b.o", "pad.o"]


def test_link_order_unchanged_on_other_targets_or_when_disabled(tmp_path, monkeypatch):
    def fail(*args):
        raise AssertionError("placement must not run")
    monkeypatch.setattr(P, "placeObjects", fail)
    monkeypatch.setitem(globalParameters, "ICacheAwarePlacement", True)
    assert _link(tmp_path, "gfx942") == ["a.o", "b.o"]
    monkeypatch.setitem(globalParameters, "ICacheAwarePlacement", False)
    assert _link(tmp_path, "gfx1250") == ["a.o", "b.o"]


def test_link_falls_back_to_plain_order_on_unreadable_objects(tmp_path, monkeypatch):
    monkeypatch.setitem(globalParameters, "ICacheAwarePlacement", True)
    (tmp_path / "a.o").write_bytes(b"not an elf")
    linker = _RecordingLinker()
    job = ([str(tmp_path / "a.o")], tmp_path / "x.co.raw", tmp_path / "x.co", "gfx1250")
    A._linkAndBundle(linker, _StubBundler(), True, 1, job)
    assert linker.calls == [[str(tmp_path / "a.o")]]


def _clang():
    for c in ("/opt/rocm/llvm/bin/clang", shutil.which("clang")):
        if c and Path(c).exists():
            return c
    return None


@pytest.mark.skipif(_clang() is None, reason="needs the ROCm clang to assemble a gfx1250 object")
def test_read_object_and_place_with_a_real_assembler(tmp_path):
    src = tmp_path / "k.s"
    body = "".join(f"{n}:\n  .rept {(b - a) // 4}\n  s_nop 1\n  .endr\n"
                   for (n, a), (_, b) in zip(sorted(_LABELS_B0.items(), key=lambda x: x[1]),
                                             sorted(_LABELS_B0.items(), key=lambda x: x[1])[1:] + [("end", _SIZE)]))
    src.write_text('.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"\n.text\n.p2align 8\n.globl kern\n.type kern,@function\n'
                   "kern:\n  .rept 0x31C4 / 4\n  s_nop 1\n  .endr\n" + body)
    obj = tmp_path / "k.o"
    subprocess.run([_clang(), "-x", "assembler", "--target=amdgcn-amd-amdhsa", "-mcpu=gfx1250",
                    "-mcode-object-version=5", "-c", str(src), "-o", str(obj)], check=True)
    info = P.readObject(str(obj))
    assert info.size == _SIZE and info.labels == _LABELS_B0 and info.padLines == set()
    filler = tmp_path / "f.s"
    filler.write_text('.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"\n.text\n.p2align 8\n.rept 0x26300 / 4\n  s_nop 1\n.endr\n')
    fobj = tmp_path / "f.o"
    subprocess.run([_clang(), "-x", "assembler", "--target=amdgcn-amd-amdhsa", "-mcpu=gfx1250",
                    "-mcode-object-version=5", "-c", str(filler), "-o", str(fobj)], check=True)
    order, padded, padBytes = P.placeObjects(_clang(), "gfx1250", [str(fobj), str(obj)], tmp_path)
    assert padded == 1 and padBytes > 0
    elf = tmp_path / "out.elf"
    subprocess.run([_clang(), "--target=amdgcn-amd-amdhsa", "-o", str(elf), *order], check=True)
    nm = subprocess.run([str(Path(_clang()).with_name("llvm-nm")), str(elf)], capture_output=True, text=True).stdout
    kern = next(int(l.split()[0], 16) for l in nm.splitlines() if l.endswith(" kern"))
    assert P._KernelModel(info).cost(kern) == 0
