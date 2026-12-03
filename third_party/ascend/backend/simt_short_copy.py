"""Identify fixed-tiling short copies for SIMT-only routing on 950PR.

Use verified optimized TTIR. The caller must separately verify disjoint writes,
read/write independence across programs and in-bounds, non-wrapping offsets
for the actual inputs.
"""

import math
import re

# Admit only tested widths through 512 B. The 1 KiB case at grid 512
# did not sustain a greater-than-5% gain over SIMD.
SHORT_COPY_SPANS_BYTES = frozenset({64, 128, 256, 512})
MIN_PROGRAMS = 512
_PTR = re.compile(r"tensor<(\d+)x!tt\.ptr<(bf16|f32)>>")
_PRED = re.compile(r"tensor<\d+xi1>")
_SCALAR = frozenset({
    "tt.get_program_id", "tt.get_num_programs", "tt.addptr", "tt.load",
    "arith.constant", "arith.addi", "arith.subi", "arith.muli", "arith.divsi",
    "arith.divui", "arith.remsi", "arith.remui", "arith.andi", "arith.ori",
    "arith.xori", "arith.cmpi", "arith.cmpf", "arith.select", "arith.extsi",
    "arith.extui", "arith.trunci", "arith.index_cast", "arith.addf", "arith.subf",
    "arith.mulf", "arith.divf", "arith.minsi", "arith.maxsi",
    "tt.func", "tt.return", "scf.for", "scf.if", "scf.yield", "builtin.module",
})


def grid_rejection(grid, *, independent_programs):
    """independent_programs is an input contract, never inferred from grid size."""
    if independent_programs is not True:
        return "unverified_program_independence"
    if not isinstance(grid, (tuple, list)) or not 1 <= len(grid) <= 3:
        return "unknown_grid"
    if any(type(n) is not int or n <= 0 for n in grid):
        return "unknown_grid"
    return "grid_below_512" if math.prod(grid) < MIN_PROGRAMS else None


def short_copy_structure(module):
    """Return (reason or None, proven byte spans) for one optimized kernel."""
    ops = []
    module.walk(ops.append)
    if sum(op.get_name() == "tt.func" for op in ops) != 1:
        return "expected_one_function", ()
    defs = {}
    vectors = set()
    for op in ops:
        for i in range(op.get_num_results()):
            v = op.get_result(i)
            defs[v.id()] = op
            if "tensor<" in str(v.get_type()):
                vectors.add(v.id())

    used = set()
    spans = set()
    copied = set()
    reads = set()

    def name(v):
        op = defs.get(v.id())
        return op.get_name() if op is not None else None

    def args(v):
        op = defs[v.id()]
        return tuple(op.get_operand(i) for i in range(op.get_num_operands()))

    def uniform(v):
        if name(v) != "tt.splat" or "tensor<" in str(args(v)[0].get_type()):
            return False
        used.add(v.id())
        return True

    def unit_stride(v):
        # A common scalar base plus one consecutive make_range. Per-lane
        # indices loaded from memory and integer narrowing are not certified.
        if name(v) == "tt.make_range":
            used.add(v.id())
            return True
        if name(v) == "arith.addi":
            a, b = args(v)
            if (uniform(a) and unit_stride(b)) or (uniform(b) and unit_stride(a)):
                used.add(v.id())
                return True
        return False

    def mask_input(v):
        if v.id() not in vectors:
            return True
        if name(v) in {"arith.extsi", "arith.extui"} and mask_input(args(v)[0]):
            used.add(v.id())
            return True
        if name(v) in {"arith.constant", "tt.load"} or uniform(v) or unit_stride(v):
            used.add(v.id())
            return True
        return False

    def predicate(v):
        if not _PRED.fullmatch(str(v.get_type())):
            return False
        op = name(v)
        if op in {"arith.cmpi", "arith.cmpf"}:
            ok = all(mask_input(x) for x in args(v))
        elif op in {"arith.andi", "arith.ori", "arith.xori"}:
            ok = all(predicate(x) for x in args(v))
        else:
            ok = op == "arith.constant" or uniform(v)
        if ok:
            used.add(v.id())
        return ok

    for op in ops:
        kind = op.get_name()
        operands = [op.get_operand(i) for i in range(op.get_num_operands())]
        results = [op.get_result(i) for i in range(op.get_num_results())]
        if not any("tensor<" in str(v.get_type()) for v in operands + results):
            if kind not in _SCALAR:
                return "unsupported_scalar_operation:" + kind, ()
            continue
        if kind not in {"tt.load", "tt.store"}:
            # Reject vector side effects, calls, reductions and region edges,
            # including operations without results. Value roles are checked below.
            if kind not in {"tt.addptr", "tt.splat", "tt.make_range", "arith.constant",
                            "arith.cmpi", "arith.cmpf", "arith.andi", "arith.ori",
                            "arith.xori", "arith.addi", "arith.extsi", "arith.extui"}:
                return "unsupported_vector_operation:" + kind, ()
            continue
        ptr = operands[0]
        typ = _PTR.fullmatch(str(ptr.get_type()))
        if not typ or name(ptr) != "tt.addptr":
            return "unknown_vector_pointer", ()
        base, offset = args(ptr)
        if not uniform(base) or not unit_stride(offset):
            return "unproven_contiguous_window", ()
        n, dtype = typ.groups()
        width = int(n) * {"bf16": 2, "f32": 4}[dtype]
        if width not in SHORT_COPY_SPANS_BYTES or (dtype == "f32" and width != 256):
            return "unsupported_span:" + str(width), ()
        spans.add(width)
        used.add(ptr.id())
        if kind == "tt.store":
            if name(operands[1]) != "tt.load":
                return "payload_is_not_a_direct_copy", ()
            copied.add(operands[1].id())
            tail = operands[2:]
        else:
            reads.add(results[0].id())
            tail = operands[1:]
        if tail and not predicate(tail[0]):
            return "unsupported_mask", ()
        if len(tail) > 1:
            if name(tail[1]) != "arith.constant" and not uniform(tail[1]):
                return "unsupported_masked_load_fill", ()
            used.add(tail[1].id())
    if not copied or not copied <= reads:
        return "no_vector_copy", ()
    if vectors - used - copied:
        return "vector_value_outside_address_mask_or_copy", ()
    return None, tuple(sorted(spans))


def short_copy_rejection(module, grid, *, independent_programs):
    """Return None only for a candidate that satisfies both quantitative gates."""
    reason = grid_rejection(grid, independent_programs=independent_programs)
    return reason or short_copy_structure(module)[0]


if __name__ == "__main__":
    import argparse
    import json
    from triton._C.libtriton import ir
    from triton._C.libtriton.ascend import ir as ascend_ir

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ttir", help="Optimized TTIR from this workload")
    parser.add_argument("--grid", nargs="+", type=int, required=True)
    parser.add_argument("--independent-programs", action="store_true",
                        help="Caller verified disjoint, independent in-bounds accesses")
    launch = parser.parse_args()
    context = ir.context()
    ir.load_dialects(context)
    ascend_ir.load_dialects(context)
    module = ir.parse_mlir_module(launch.ttir, context)
    structure, spans = short_copy_structure(module)
    gate = grid_rejection(launch.grid, independent_programs=launch.independent_programs)
    print(json.dumps({"candidate": not (structure or gate), "byte_spans": spans,
                      "structure_rejection": structure, "grid_rejection": gate}))
