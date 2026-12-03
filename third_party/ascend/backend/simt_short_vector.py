"""Screen whole-kernel TTIR for one-dimensional vectors up to 512 bytes."""

import re


_MAX_VECTOR_BYTES = 512
_TESTED_GRIDS = frozenset({512, 1024, 2048, 4096})
_SHAPED_TYPE = re.compile(r"(?:tensor|vector)<((?:(?:[0-9]+|\?)x)*)([^,>]+)")
_NUMERIC_TYPE = re.compile(r"(?:[su]?i|f)([1-9][0-9]*)(?:[A-Za-z0-9]*)")
_FLOAT_BITS = {"bf16": 16, "tf32": 32}


def _element_bits(element):
    if element in _FLOAT_BITS:
        return _FLOAT_BITS[element]
    matched = _NUMERIC_TYPE.fullmatch(element)
    return int(matched[1]) if matched else None


def short_vector_structure(module):
    """Return (reason, maximum logical payload in bytes) for verified TTIR.

    Inspect numeric operands and results and vector memory payloads. Pointer
    arrays used as addresses contribute their rank and the pointed-to payload
    at memory operations. They do not contribute raw pointer storage.
    """
    ops = []
    module.walk(ops.append)
    maximum = 0
    for op in ops:
        name = op.get_name()
        operands = [op.get_operand(i) for i in range(op.get_num_operands())]
        results = [op.get_result(i) for i in range(op.get_num_results())]
        for i, value in enumerate(operands + results):
            value_type = str(value.get_type())
            if not value_type.startswith(("tensor<", "vector<")):
                continue
            matched = _SHAPED_TYPE.match(value_type)
            if matched is None or not re.fullmatch(r"[1-9][0-9]*x", matched[1]):
                return "unsupported_vector_rank_or_shape", None
            width = int(matched[1][:-1])
            element = matched[2]
            if element.startswith("!tt.ptr<"):
                if i == 0 and name in {"tt.load", "tt.store", "tt.atomic_rmw", "tt.atomic_cas"}:
                    bits = _element_bits(element.removeprefix("!tt.ptr<"))
                elif (name == "tt.load" and i >= len(operands)) or (name == "tt.store" and i == 1):
                    bits = 64
                else:
                    continue
            else:
                bits = _element_bits(element)
            if bits is None:
                return "unsupported_vector_element_type", None
            maximum = max(maximum, (width * bits + 7) // 8)
    if maximum == 0:
        return "no_vector_payload", None
    return ("vector_payload_over_512_bytes" if maximum > _MAX_VECTOR_BYTES else None), maximum


def short_vector_program_count(grid):
    """Return the program count for a validated one-dimensional launch."""
    if (not isinstance(grid, (tuple, list)) or not 1 <= len(grid) <= 3
            or any(type(size) is not int or size != 1 for size in grid[1:])
            or type(grid[0]) is not int or grid[0] not in _TESTED_GRIDS):
        return 0
    return grid[0]


def short_vector_rejection(module, grid, *, independent_programs):
    """Return the first reason a launch cannot use this rule."""
    if independent_programs is not True:
        return "unverified_program_independence"
    if not short_vector_program_count(grid):
        return "unqualified_grid"
    return short_vector_structure(module)[0]
