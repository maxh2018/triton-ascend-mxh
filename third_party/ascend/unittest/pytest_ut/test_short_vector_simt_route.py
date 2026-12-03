import pytest

import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.ascend.simt_short_vector import short_vector_rejection, short_vector_structure


@pytest.mark.parametrize(
    ("vector_type", "expected"),
    [
        ("tensor<128xf32>", (None, 512)),
        ("tensor<256xbf16>", (None, 512)),
        ("tensor<64xi64>", (None, 512)),
        ("tensor<256xf32>", ("vector_payload_over_512_bytes", 1024)),
        ("tensor<8x8xf32>", ("unsupported_vector_rank_or_shape", None)),
        ("i32", ("no_vector_payload", None)),
    ],
)
def test_short_vector_structure(tmp_path, vector_type, expected):
    zero = "0.0" if vector_type.endswith(("xf32>", "xbf16>")) else "0"
    literal = f"dense<{zero}>" if vector_type.startswith("tensor") else zero
    source = tmp_path / "short_vector.mlir"
    source.write_text(f"""
module {{
    tt.func public @test() {{
        %0 = arith.constant {literal} : {vector_type}
        tt.return
    }}
}}
""")
    context = ir.context()
    ir.load_dialects(context)
    module = ir.parse_mlir_module(str(source), context)
    assert short_vector_structure(module) == expected


@pytest.mark.parametrize(
    ("grid", "independent", "expected"),
    [
        ((512,), True, "no_vector_payload"),
        ((1024, 1), True, "no_vector_payload"),
        ((2048, 1, 1), True, "no_vector_payload"),
        ((4096,), True, "no_vector_payload"),
        ((1, 512), True, "unqualified_grid"),
        ((512, 2), True, "unqualified_grid"),
        ((513,), True, "unqualified_grid"),
        ((8192,), True, "unqualified_grid"),
        ((512,), False, "unverified_program_independence"),
    ],
)
def test_short_vector_launch_gate(grid, independent, expected):
    class EmptyModule:
        def walk(self, callback):
            pass

    assert short_vector_rejection(EmptyModule(), grid, independent_programs=independent) == expected


@triton.jit
def add_one(x, y, TILE: tl.constexpr):
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    tl.store(y + offsets, tl.load(x + offsets) + 1)


def test_short_vector_route_and_grid_cache(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    target = triton.runtime.driver.active.get_current_target()
    if target.backend != "npu" or not target.arch.startswith("Ascend950PR"):
        pytest.skip("requires Ascend 950PR")
    monkeypatch.delenv("TRITON_ASCEND_COMPILE_MODE", raising=False)

    programs, tile = 512, 128
    x = torch.arange(programs * tile, device="npu", dtype=torch.float32)
    y = torch.empty_like(x)
    eligible = add_one[lambda args: (512, 1)](x, y, tile, assume_short_vector_independent=True)
    assert eligible.metadata.short_vector_simt_selected
    assert eligible.metadata.compile_mode == "simt_only"
    assert eligible.metadata.parallel_mode == "simt"
    assert eligible.metadata.num_warps == 4
    assert eligible.metadata.superblock_factor == 8
    torch.testing.assert_close(y, x + 1, rtol=0, atol=0)

    # Reuse the exact arguments and specialization with a different grid.
    rejected = add_one[(511,)](x, y, tile, assume_short_vector_independent=True)
    assert rejected.hash != eligible.hash
    assert rejected.metadata.compile_mode == "simd_simt_template"
    explicit = add_one[(512,)](x, y, tile, assume_short_vector_independent=True, compile_mode="simd_simt_template")
    assert explicit.metadata.compile_mode == "simd_simt_template"
    implicit = add_one[(512,)](x, y, tile)
    assert implicit.metadata.compile_mode == "simd_simt_template"
