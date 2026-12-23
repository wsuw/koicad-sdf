from __future__ import annotations

import concurrent.futures
import sys
import time

import manifold3d as m3d
import pytest

from koicad_sdf import (
    SUPPORTED_SDF_PRESETS,
    OrganicMeshError,
    SdfSandboxViolationError,
    evaluate_sdf_preset,
    execute_sdf_script,
    validate_sdf_script_ast,
)

_DEFAULT_BOX = {
    "size": (60.0, 60.0, 60.0),
    "min": (-30.0, -30.0, 0.0),
    "max": (30.0, 30.0, 60.0),
    "center": (0.0, 0.0, 30.0),
    "world_min": (-30.0, -30.0, 0.0),
    "world_max": (30.0, 30.0, 60.0),
}


def _assert_watertight(man: m3d.Manifold) -> None:
    assert isinstance(man, m3d.Manifold)
    assert man.status() == m3d.Error.NoError
    assert man.num_tri() > 0
    assert man.volume() > 0.0


_ESCAPE_AND_DOS_SCRIPTS: list[tuple[str, str]] = [
    # Imports & module proxies
    (
        "import_os",
        "import os\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "import_itertools",
        "import itertools\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "from_pathlib",
        "from pathlib import Path\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "typing_sys_attr",
        "import typing\ndef build(sdf, m3d, params, box):\n    _ = typing.sys\n    return sdf.sphere(10)\n",
    ),
    (
        "from_typing_sys",
        "from typing import sys\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "from_typing_wildcard",
        "from typing import *\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "from_math_wildcard",
        "from math import *\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "typing_proxy_mutation",
        "import typing\ndef build(sdf, m3d, params, box):\n    typing.Any = 1\n    return sdf.sphere(10)\n",
    ),
    (
        "math_factorial_dos",
        "import math\ndef build(sdf, m3d, params, box):\n    _ = math.factorial(100000)\n    return sdf.sphere(10)\n",
    ),
    (
        "math_comb_dos",
        "import math\ndef build(sdf, m3d, params, box):\n    _ = math.comb(100000, 50000)\n    return sdf.sphere(10)\n",
    ),
    (
        "math_perm_dos",
        "import math\ndef build(sdf, m3d, params, box):\n    _ = math.perm(100000)\n    return sdf.sphere(10)\n",
    ),
    (
        "math_prod_dos",
        "import math\ndef build(sdf, m3d, params, box):\n    _ = math.prod([2, 3])\n    return sdf.sphere(10)\n",
    ),
    (
        "from_math_factorial",
        "from math import factorial\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "math_lcm_dos",
        "import math\ndef build(sdf, m3d, params, box):\n    _ = math.lcm(12, 18)\n    return sdf.sphere(10)\n",
    ),
    (
        "math_sumprod_dos",
        "import math\ndef build(sdf, m3d, params, box):\n    _ = math.sumprod([1, 2], [3, 4])\n    return sdf.sphere(10)\n",
    ),
    (
        "from_typing_typed_dict",
        "from typing import TypedDict\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "typing_typed_dict_attr",
        "import typing\ndef build(sdf, m3d, params, box):\n    _ = typing.TypedDict\n    return sdf.sphere(10)\n",
    ),
    (
        "pep695_typevar_func",
        "def f[T](x: T) -> T:\n    return x\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "pep695_paramspec_func",
        "def f[**P](x):\n    return x\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "pep695_typevartuple_func",
        "def f[*Ts](x):\n    return x\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "bytes_literal",
        'def build(sdf, m3d, params, box):\n    _ = b"a" * 100000\n    return sdf.sphere(10)\n',
    ),
    (
        "str_encode",
        'def build(sdf, m3d, params, box):\n    _ = "a".encode()\n    return sdf.sphere(10)\n',
    ),
    (
        "int_to_bytes",
        'def build(sdf, m3d, params, box):\n    _ = (1).to_bytes(100000, "big")\n    return sdf.sphere(10)\n',
    ),
    (
        "int_from_bytes",
        'def build(sdf, m3d, params, box):\n    _ = int.from_bytes([], "big")\n    return sdf.sphere(10)\n',
    ),
    (
        "attr_store_on_function",
        (
            "def build(sdf, m3d, params, box):\n"
            '    build.x = "a"\n'
            "    build.x *= 100000\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "attr_del_on_function",
        "def build(sdf, m3d, params, box):\n    del build.x\n    return sdf.sphere(10)\n",
    ),
    # Forbidden AST constructs
    (
        "while_loop",
        "def build(sdf, m3d, params, box):\n    while True:\n        pass\n",
    ),
    (
        "class_def",
        "class X:\n    pass\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "async_def",
        "async def bad():\n    return 1\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "yield_generator",
        "def gen():\n    yield 1\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "match_case_stmt",
        (
            "def build(sdf, m3d, params, box):\n"
            "    match params:\n"
            "        case {}:\n"
            "            return sdf.sphere(10)\n"
        ),
    ),
    (
        "type_alias_stmt",
        "type Alias = int\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(10)\n",
    ),
    (
        "try_star_stmt",
        (
            "def build(sdf, m3d, params, box):\n"
            "    try:\n"
            "        return sdf.sphere(10)\n"
            "    except* ValueError:\n"
            "        return sdf.sphere(10)\n"
        ),
    ),
    (
        "bare_except",
        (
            "def build(sdf, m3d, params, box):\n"
            "    try:\n"
            "        return sdf.sphere(10)\n"
            "    except:\n"
            "        return sdf.sphere(10)\n"
        ),
    ),
    (
        "except_base_exception",
        (
            "def build(sdf, m3d, params, box):\n"
            "    try:\n"
            "        return sdf.sphere(10)\n"
            "    except BaseException:\n"
            "        return sdf.sphere(10)\n"
        ),
    ),
    (
        "except_handler_forbidden_name",
        (
            "def build(sdf, m3d, params, box):\n"
            "    try:\n"
            "        return sdf.sphere(10)\n"
            "    except ValueError as open:\n"
            "        return sdf.sphere(10)\n"
        ),
    ),
    (
        "global_forbidden_name",
        "def build(sdf, m3d, params, box):\n    global __builtins__\n    return sdf.sphere(10)\n",
    ),
    (
        "nonlocal_forbidden_name",
        (
            "def build(sdf, m3d, params, box):\n"
            "    def inner():\n"
            "        nonlocal eval\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "keyword_arg_forbidden_name",
        "def build(sdf, m3d, params, box):\n    _ = dict(eval=1)\n    return sdf.sphere(10)\n",
    ),
    # Forbidden builtins & escape attempts
    (
        "open_call",
        'def build(sdf, m3d, params, box):\n    open("/etc/passwd")\n    return sdf.sphere(10)\n',
    ),
    (
        "open_alias",
        "def build(sdf, m3d, params, box):\n    f = open\n    return sdf.sphere(10)\n",
    ),
    (
        "bytes_oom",
        "def build(sdf, m3d, params, box):\n    _ = bytes(1000000000)\n    return sdf.sphere(10)\n",
    ),
    (
        "two_arg_iter_infinite",
        (
            "def build(sdf, m3d, params, box):\n"
            "    for _ in iter(int, 1):\n"
            "        pass\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "type_level_set",
        (
            "def build(sdf, m3d, params, box):\n"
            "    m = m3d.Manifold.cube((10, 10, 10))\n"
            "    return type(m).level_set(lambda x, y, z: 1.0, (0, 0, 0, 1, 1, 1), 0.5)\n"
        ),
    ),
    # Manifold / CrossSection / SDF3 surface escape & mutation
    (
        "to_mesh_tofile",
        (
            "def build(sdf, m3d, params, box):\n"
            "    m = m3d.Manifold.cube((10, 10, 10))\n"
            '    m.to_mesh().vert_properties.tofile("/tmp/x")\n'
            "    return m\n"
        ),
    ),
    (
        "to_mesh64",
        (
            "def build(sdf, m3d, params, box):\n"
            "    m = m3d.Manifold.cube((10, 10, 10))\n"
            "    _ = m.to_mesh64()\n"
            "    return m\n"
        ),
    ),
    (
        "to_polygons",
        (
            "def build(sdf, m3d, params, box):\n"
            "    cs = m3d.CrossSection.circle(10, 16)\n"
            "    _ = cs.to_polygons()\n"
            "    return cs.extrude(10)\n"
        ),
    ),
    (
        "warp_batch",
        (
            "def build(sdf, m3d, params, box):\n"
            "    m = m3d.Manifold.cube((10, 10, 10))\n"
            "    return m.warp_batch(lambda p: p)\n"
        ),
    ),
    (
        "refine_dos",
        (
            "def build(sdf, m3d, params, box):\n"
            "    m = m3d.Manifold.cube((10, 10, 10))\n"
            "    return m.refine(5000)\n"
        ),
    ),
    (
        "minkowski_sum_dos",
        (
            "def build(sdf, m3d, params, box):\n"
            "    m = m3d.Manifold.cube((10, 10, 10))\n"
            "    return m.minkowski_sum(m)\n"
        ),
    ),
    (
        "set_properties",
        (
            "def build(sdf, m3d, params, box):\n"
            "    m = m3d.Manifold.cube((10, 10, 10))\n"
            "    return m.set_properties(3, lambda p, old: p)\n"
        ),
    ),
    (
        "from_mesh",
        "def build(sdf, m3d, params, box):\n    return m3d.Manifold.from_mesh(None)\n",
    ),
    (
        "manifold_instance_sphere_bypass",
        (
            "def build(sdf, m3d, params, box):\n"
            "    m = m3d.Manifold.cube((10, 10, 10))\n"
            "    return m.sphere(10, 5000)\n"
        ),
    ),
    (
        "manifold_instance_slice",
        (
            "def build(sdf, m3d, params, box):\n"
            "    m = m3d.Manifold.cube((10, 10, 10))\n"
            "    _ = m.slice(0.5)\n"
            "    return m\n"
        ),
    ),
    (
        "manifold_instance_reserve_ids",
        (
            "def build(sdf, m3d, params, box):\n"
            "    m = m3d.Manifold.cube((10, 10, 10))\n"
            "    _ = m.reserve_ids(10)\n"
            "    return m\n"
        ),
    ),
    (
        "dunder_mro",
        (
            "def build(sdf, m3d, params, box):\n"
            "    x = sdf.sphere(10)\n"
            "    _ = x.__class__.__mro__\n"
            "    return x\n"
        ),
    ),
    (
        "single_underscore_raw_attr",
        (
            "def build(sdf, m3d, params, box):\n"
            "    cs = m3d.CrossSection.circle(10, 16)\n"
            "    _ = cs._raw()\n"
            "    return cs.extrude(10)\n"
        ),
    ),
    (
        "single_underscore_fn_attr",
        (
            "def build(sdf, m3d, params, box):\n"
            "    x = sdf.sphere(10)\n"
            "    _ = x._fn\n"
            "    return x\n"
        ),
    ),
    (
        "proxy_mutation_sdf",
        "def build(sdf, m3d, params, box):\n    sdf.sphere = lambda r: r\n    return sdf.sphere(10)\n",
    ),
    (
        "proxy_mutation_m3d",
        "def build(sdf, m3d, params, box):\n    m3d.Manifold = None\n    return sdf.sphere(10)\n",
    ),
    (
        "proxy_mutation_enum",
        "def build(sdf, m3d, params, box):\n    m3d.OpType.Add = 0\n    return sdf.sphere(10)\n",
    ),
    (
        "str_format_escape",
        (
            "def build(sdf, m3d, params, box):\n"
            '    _ = "{0.__class__}".format(params)\n'
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "raw_sdf3_constructor",
        "def build(sdf, m3d, params, box):\n    return sdf.SDF3(lambda p: p)\n",
    ),
    (
        "manifold_fill_rule",
        "def build(sdf, m3d, params, box):\n    _ = m3d.FillRule\n    return sdf.sphere(10)\n",
    ),
    (
        "manifold_compose",
        "def build(sdf, m3d, params, box):\n    return m3d.Manifold.compose([])\n",
    ),
    (
        "manifold_smooth",
        "def build(sdf, m3d, params, box):\n    return m3d.Manifold.smooth([])\n",
    ),
    (
        "missing_build_fn",
        "def helper(x):\n    return x + 1\n",
    ),
    (
        "oversized_script_over_32k",
        "def build(sdf, m3d, params, box):\n"
        + ("    # " + "a" * 80 + "\n") * 450
        + "    return sdf.sphere(10)\n",
    ),
    # C-level CPU/OOM DoS vectors
    (
        "pow_op_bignum_dos",
        "def build(sdf, m3d, params, box):\n    _ = 10 ** 10_000_000\n    return sdf.sphere(10)\n",
    ),
    (
        "pow_builtin_bignum_dos",
        "def build(sdf, m3d, params, box):\n    _ = pow(10, 10_000_000)\n    return sdf.sphere(10)\n",
    ),
    (
        "pow_augassign_dos",
        "def build(sdf, m3d, params, box):\n    x = 10\n    x **= 10_000_000\n    return sdf.sphere(10)\n",
    ),
    (
        "lshift_bignum_dos",
        "def build(sdf, m3d, params, box):\n    _ = 1 << 10_000_000\n    return sdf.sphere(10)\n",
    ),
    (
        "list_mul_oom",
        "def build(sdf, m3d, params, box):\n    _ = [0] * (10 ** 9)\n    return sdf.sphere(10)\n",
    ),
    (
        "str_mul_oom",
        'def build(sdf, m3d, params, box):\n    _ = "a" * 100000\n    return sdf.sphere(10)\n',
    ),
    (
        "str_doubling_oom",
        (
            "def build(sdf, m3d, params, box):\n"
            '    s = "a" * 2048\n'
            "    s += s\n"
            "    s += s\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "list_extend_doubling_oom",
        (
            "def build(sdf, m3d, params, box):\n"
            "    a = [0] * 1000\n"
            "    a.extend(a)\n"
            "    a.extend(a)\n"
            "    a.extend(a)\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "percent_format_oom",
        'def build(sdf, m3d, params, box):\n    _ = "%100000000s" % "a"\n    return sdf.sphere(10)\n',
    ),
    (
        "fstring_width_oom",
        "def build(sdf, m3d, params, box):\n    _ = f\"{'a':100000000}\"\n    return sdf.sphere(10)\n",
    ),
    (
        "fstring_dynamic_spec",
        "def build(sdf, m3d, params, box):\n    n = 100000\n    _ = f\"{'a':{n}}\"\n    return sdf.sphere(10)\n",
    ),
    (
        "fstring_doubling_oom",
        (
            "def build(sdf, m3d, params, box):\n"
            '    s = "a" * 2048\n'
            '    s = f"{s}{s}{s}"\n'
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "int_add_bit_length_dos",
        (
            "def build(sdf, m3d, params, box):\n"
            "    x = 2 ** 4094\n"
            "    x = x + x\n"
            "    x = x + x\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "str_zfill_oom",
        'def build(sdf, m3d, params, box):\n    _ = "1".zfill(1000000)\n    return sdf.sphere(10)\n',
    ),
    (
        "str_ljust_oom",
        'def build(sdf, m3d, params, box):\n    _ = "1".ljust(1000000)\n    return sdf.sphere(10)\n',
    ),
    (
        "str_rjust_oom",
        'def build(sdf, m3d, params, box):\n    _ = "1".rjust(1000000)\n    return sdf.sphere(10)\n',
    ),
    (
        "str_center_oom",
        'def build(sdf, m3d, params, box):\n    _ = "1".center(1000000)\n    return sdf.sphere(10)\n',
    ),
    (
        "str_expandtabs_oom",
        'def build(sdf, m3d, params, box):\n    _ = "\\t".expandtabs(1000000)\n    return sdf.sphere(10)\n',
    ),
    (
        "str_replace_oom",
        'def build(sdf, m3d, params, box):\n    _ = ("a" * 1000).replace("a", "b" * 1000)\n    return sdf.sphere(10)\n',
    ),
    (
        "str_join_oom",
        'def build(sdf, m3d, params, box):\n    _ = ("a" * 1000).join(["x"] * 1000)\n    return sdf.sphere(10)\n',
    ),
    (
        "slice_assign_oom",
        (
            "def build(sdf, m3d, params, box):\n"
            "    a = [0]\n"
            "    a[0:0] = a\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "slice_del_forbidden",
        (
            "def build(sdf, m3d, params, box):\n"
            "    a = [0, 1, 2]\n"
            "    del a[0:1]\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "slice_builtin_bypass",
        (
            "def build(sdf, m3d, params, box):\n"
            "    a = [0]\n"
            "    a[slice(0, 0)] = a\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "call_starred_unpack_oom",
        (
            "def build(sdf, m3d, params, box):\n"
            "    a = [0] * 1000\n"
            "    _ = max(*a, *a, *a, *a, *a)\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "call_kwargs_unpack_oom",
        (
            "def build(sdf, m3d, params, box):\n"
            "    a = [0] * 3000\n"
            '    d = {f"k{i}": i for i in range(1500)}\n'
            "    def f(*args, **kwargs):\n"
            "        return 0\n"
            "    _ = f(*a, **d)\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "call_kwargs_forbidden_key",
        (
            "def build(sdf, m3d, params, box):\n"
            '    _ = dict(**{"eval": 1})\n'
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "str_translate_oom",
        (
            "def build(sdf, m3d, params, box):\n"
            '    _ = ("a" * 1000).translate({97: "b" * 1000})\n'
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "str_translate_bound_method_oom",
        (
            "def build(sdf, m3d, params, box):\n"
            '    fn = ("a" * 1000).translate\n'
            '    _ = fn({97: "b" * 1000})\n'
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "starred_list_doubling_oom",
        (
            "def build(sdf, m3d, params, box):\n"
            "    a = [0] * 1000\n"
            "    a = [*a, *a, *a, *a, *a]\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "starred_tuple_doubling_oom",
        (
            "def build(sdf, m3d, params, box):\n"
            "    a = (0,) * 1000\n"
            "    a = (*a, *a, *a, *a, *a)\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "sum_list_concat_oom",
        "def build(sdf, m3d, params, box):\n    _ = sum([[0] * 100] * 50, [])\n    return sdf.sphere(10)\n",
    ),
    (
        "sum_int_bitlength_oom",
        (
            "def build(sdf, m3d, params, box):\n"
            "    x = 2 ** 4094\n"
            "    _ = sum([x, x, x, x])\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "exponential_sdf_dag_explosion",
        (
            "def build(sdf, m3d, params, box):\n"
            "    s = sdf.sphere(10.0, center=box['center'])\n"
            "    for _ in range(30):\n"
            "        s = s | s\n"
            "    return s\n"
        ),
    ),
    (
        "spline_tube_dag_cost_explosion",
        (
            "def build(sdf, m3d, params, box):\n"
            "    pts = [(float(i), 0.0, 10.0) for i in range(100)]\n"
            "    return sdf.spline_tube(pts, radius=3.0, samples_per_seg=20)\n"
        ),
    ),
    (
        "vec3_unbounded_generator_budget",
        (
            "def build(sdf, m3d, params, box):\n"
            "    return m3d.Manifold.cube((float(i) for i in range(100)))\n"
        ),
    ),
    (
        "vec2_unbounded_generator_budget",
        (
            "def build(sdf, m3d, params, box):\n"
            "    return m3d.CrossSection.square((float(i) for i in range(100))).extrude(10.0)\n"
        ),
    ),
    # Trace / recursion / budget caps & un-catchable _SandboxAbort
    (
        "range_cap_exceeded",
        (
            "def build(sdf, m3d, params, box):\n"
            "    s = 0\n"
            "    for i in range(5000):\n"
            "        s += i\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "nested_loop_trace_overflow",
        (
            "def build(sdf, m3d, params, box):\n"
            "    x = 0\n"
            "    for i in range(600):\n"
            "        for j in range(600):\n"
            "            x += 1\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "try_except_swallow_trace_abort",
        (
            "def build(sdf, m3d, params, box):\n"
            "    try:\n"
            "        x = 0\n"
            "        for i in range(600):\n"
            "            for j in range(600):\n"
            "                x += 1\n"
            "    except Exception:\n"
            "        pass\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "try_finally_return_swallow_trace_abort",
        (
            "def build(sdf, m3d, params, box):\n"
            "    try:\n"
            "        x = 0\n"
            "        for i in range(600):\n"
            "            for j in range(600):\n"
            "                x += 1\n"
            "    finally:\n"
            "        return sdf.sphere(10)\n"
        ),
    ),
    (
        "try_finally_return_swallow_oom_abort",
        (
            "def build(sdf, m3d, params, box):\n"
            "    try:\n"
            "        _ = [0] * 10000\n"
            "    finally:\n"
            "        return sdf.sphere(10)\n"
        ),
    ),
    (
        "deep_recursion",
        (
            "def rec(n):\n"
            "    return rec(n + 1)\n"
            "def build(sdf, m3d, params, box):\n"
            "    rec(0)\n"
            "    return sdf.sphere(10)\n"
        ),
    ),
    (
        "spline_tube_too_many_points",
        (
            "def build(sdf, m3d, params, box):\n"
            "    pts = [(float(i), 0.0, 10.0) for i in range(300)]\n"
            "    return sdf.spline_tube(pts, radius=3.0)\n"
        ),
    ),
    (
        "union_all_too_many_shapes",
        (
            "def build(sdf, m3d, params, box):\n"
            "    shapes = [sdf.sphere(5.0) for _ in range(300)]\n"
            "    return sdf.union_all(shapes)\n"
        ),
    ),
    (
        "to_manifold_call_cap",
        (
            "def build(sdf, m3d, params, box):\n"
            "    s = sdf.sphere(12.0, center=box['center'])\n"
            "    m = sdf.to_manifold(s, box, resolution=16)\n"
            "    for _ in range(16):\n"
            "        m = sdf.to_manifold(s, box, resolution=16)\n"
            "    return m\n"
        ),
    ),
    (
        "polygon_nested_contour_vertex_budget",
        (
            "def build(sdf, m3d, params, box):\n"
            "    contour = [(float(i), 0.0) for i in range(200)]\n"
            "    contours = [contour for _ in range(30)]\n"
            "    return m3d.CrossSection.polygon(contours).extrude(10.0)\n"
        ),
    ),
    (
        "hull_points_generator_budget",
        (
            "def build(sdf, m3d, params, box):\n"
            "    gen = ((float(i), float(j), 0.0) for i in range(100) for j in range(50))\n"
            "    return m3d.Manifold.hull_points(gen)\n"
        ),
    ),
]


@pytest.mark.parametrize(
    ("case_id", "script"),
    _ESCAPE_AND_DOS_SCRIPTS,
    ids=[c[0] for c in _ESCAPE_AND_DOS_SCRIPTS],
)
def test_sandbox_rejects_escapes_and_dos(case_id: str, script: str) -> None:
    prev_trace = sys.gettrace()
    prev_limit = sys.getrecursionlimit()

    t0 = time.perf_counter()
    with pytest.raises(SdfSandboxViolationError):
        execute_sdf_script(script, {}, _DEFAULT_BOX, resolution=24)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.5, f"{case_id} took {elapsed:.3f}s (>= 0.5s)"
    assert sys.gettrace() == prev_trace, f"sys.gettrace() leaked after {case_id}"
    assert sys.getrecursionlimit() == prev_limit, (
        f"sys.getrecursionlimit() changed after {case_id}"
    )


def test_sdf3_proxy_not_callable_and_deep_closure_chain_guarded() -> None:
    # _SafeSDF3 omits __call__, so callable(s) is False and calling s(...) fails
    non_callable_script = """
def build(sdf, m3d, params, box):
    s = sdf.sphere(15.0, center=box["center"])
    assert not callable(s)
    return s
"""
    man = execute_sdf_script(non_callable_script, {}, _DEFAULT_BOX, resolution=28)
    _assert_watertight(man)

    call_attempt_script = """
def build(sdf, m3d, params, box):
    s = sdf.sphere(15.0, center=box["center"])
    _ = s([[0.0, 0.0, 0.0]])
    return s
"""
    with pytest.raises(OrganicMeshError):
        execute_sdf_script(call_attempt_script, {}, _DEFAULT_BOX, resolution=24)

    # Deep SDF expression tree hitting RecursionError during sdf_to_manifold -> SdfSandboxViolationError
    deep_chain_script = """
def build(sdf, m3d, params, box):
    s = sdf.sphere(15.0, center=box["center"])
    for i in range(1200):
        s = s | sdf.sphere(10.0, center=box["center"])
    return s
"""
    with pytest.raises(SdfSandboxViolationError):
        execute_sdf_script(deep_chain_script, {}, _DEFAULT_BOX, resolution=16)


def test_nested_container_dag_repr_str_fstring_bounded() -> None:
    dag_script = """
def build(sdf, m3d, params, box):
    a = [0]
    for _ in range(30):
        a = [a, a]
    r = repr(a)
    s = str(a)
    f = f"{a}"
    assert len(r) <= 4096 and len(s) <= 4096 and len(f) <= 4096

    # 4-level wide branching DAG (32^4 leaf visits if unbounded) + dict_values + ValueError(dag)
    lvl0 = ["x" * 200] * 32
    lvl1 = [lvl0] * 32
    lvl2 = [lvl1] * 32
    lvl3 = [lvl2] * 32
    rw = repr(lvl3)
    dv = repr({0: lvl3}.values())
    ev = repr(ValueError(lvl3))
    assert len(rw) <= 4096 and len(dv) <= 4096 and len(ev) <= 4096

    return sdf.sphere(15.0, center=box["center"]).translate((1.0, 0.0, 0.0))
"""
    t0 = time.perf_counter()
    man = execute_sdf_script(dag_script, {}, _DEFAULT_BOX, resolution=24)
    elapsed = time.perf_counter() - t0
    _assert_watertight(man)
    assert elapsed < 1.0

    # Raising an exception carrying a deep DAG must also format safely in < 0.5s
    raise_dag_script = """
def build(sdf, m3d, params, box):
    a = [0]
    for _ in range(30):
        a = [a, a]
    raise ValueError(a)
"""
    t1 = time.perf_counter()
    with pytest.raises(OrganicMeshError) as exc_info:
        execute_sdf_script(raise_dag_script, {}, _DEFAULT_BOX, resolution=24)
    assert time.perf_counter() - t1 < 0.5
    assert len(str(exc_info.value)) <= 4_200


def test_wall_clock_timeout_guard() -> None:
    slow_script = """
def build(sdf, m3d, params, box):
    x = 0
    for i in range(500):
        for j in range(200):
            x += i * j
    return sdf.sphere(15.0, center=box["center"])
"""
    # Force an immediate deadline expiration
    with pytest.raises(SdfSandboxViolationError, match="timeout"):
        execute_sdf_script(
            slow_script,
            {},
            _DEFAULT_BOX,
            resolution=24,
            timeout_s=0.0001,
        )


def test_execute_sdf_script_returns_sdf_or_manifold() -> None:
    prev_trace = sys.gettrace()
    prev_limit = sys.getrecursionlimit()

    # 1. Script returning an SDF3 directly (with allowed math & typing imports + params deep-copy check)
    sdf_script = """
import math
from typing import Any, Mapping

def build(sdf, m3d, params: Mapping[str, Any], box):
    params["nested"]["mutated"] = True
    params["items"].append(999)
    cx, cy, cz = box["center"]
    r = float(params.get("radius", 18.0))
    extra = [1.0, 2.0]
    coords = [*extra, 3.0]
    assert sum(coords) == 6.0
    offset = math.sin(math.pi / 4.0) * 10.0
    a = sdf.sphere(r, center=(cx - offset, cy, cz))
    b = sdf.box((r * 1.4, r * 1.4, r * 1.4), center=(cx + offset, cy, cz))
    label = f"{r:.1f}"
    assert label == "16.0"
    return sdf.smooth_union(a, b, k=5.0)
"""
    caller_params = {"radius": 16.0, "nested": {"mutated": False}, "items": [1, 2]}
    tree = validate_sdf_script_ast(sdf_script)
    assert tree is not None
    man_from_sdf = execute_sdf_script(
        sdf_script,
        caller_params,
        _DEFAULT_BOX,
        resolution=40,
    )
    _assert_watertight(man_from_sdf)
    assert caller_params["nested"]["mutated"] is False
    assert caller_params["items"] == [1, 2]

    # 2. Script mixing sdf.to_manifold(...) - m3d.Manifold.cylinder(...)
    #    with m3d.CrossSection.circle(...).extrude(...) and m3d.OpType + JoinType
    mixed_script = """
def build(sdf, m3d, params, box):
    cx, cy, cz = box["center"]
    body_sdf = sdf.sphere(20.0, center=(cx, cy, cz))
    body_man = sdf.to_manifold(body_sdf, box, resolution=36)
    bore = m3d.Manifold.cylinder(80.0, 6.0, 6.0, quality=32, center=True).translate((cx, cy, cz))
    carved = body_man - bore
    collar_cs = m3d.CrossSection.circle(12.0, quality=32).offset(1.0, m3d.JoinType.Round)
    collar = collar_cs.extrude(8.0, n_divisions=4).translate((cx, cy, 4.0))
    combined = m3d.Manifold.batch_boolean([carved, collar], m3d.OpType.Add)
    assert combined.volume() > 0.0
    assert combined.surface_area() > 0.0
    assert combined.num_tri() > 0
    assert not combined.is_empty()
    assert len(combined.bounding_box()) == 6
    return combined
"""
    man_mixed = execute_sdf_script(mixed_script, {}, _DEFAULT_BOX, resolution=36)
    _assert_watertight(man_mixed)
    assert man_mixed.volume() > 0.0

    # 3. Exact clamping of quality > 128 and n_divisions > 256
    sphere_clamp_script = """
def build(sdf, m3d, params, box):
    return m3d.Manifold.sphere(10.0, quality=5000)
"""
    man_sph = execute_sdf_script(sphere_clamp_script, {}, _DEFAULT_BOX, resolution=32)
    _assert_watertight(man_sph)
    assert man_sph.num_tri() == m3d.Manifold.sphere(10.0, 128).num_tri()

    circle_clamp_script = """
def build(sdf, m3d, params, box):
    cs = m3d.CrossSection.circle(6.0, circular_segments=5000)
    return cs.extrude(20.0, n_divisions=1)
"""
    man_circ = execute_sdf_script(circle_clamp_script, {}, _DEFAULT_BOX, resolution=32)
    _assert_watertight(man_circ)
    assert (
        man_circ.num_tri()
        == m3d.CrossSection.circle(6.0, 128).extrude(20.0, 1).num_tri()
    )

    div_clamp_script = """
def build(sdf, m3d, params, box):
    cs = m3d.CrossSection.regular_polygon(6.0, n_sides=6)
    col = cs.extrude(20.0, n_divisions=5000)
    rev = m3d.CrossSection.polygon([(4.0, 0.0), (8.0, 0.0), (8.0, 4.0), (4.0, 4.0)]).revolve(quality=5000)
    hull = m3d.Manifold.hull_points([(0, 0, 0), (8, 0, 0), (0, 8, 0), (0, 0, 8)]).translate((20.0, 0.0, 0.0))
    return col + rev.translate((-20.0, 0.0, 0.0)) + hull
"""
    t0 = time.perf_counter()
    man_clamped = execute_sdf_script(div_clamp_script, {}, _DEFAULT_BOX, resolution=32)
    elapsed = time.perf_counter() - t0
    _assert_watertight(man_clamped)
    assert elapsed < 2.0
    assert man_clamped.num_tri() <= 40_000

    # 4. Returning wrong type or passing invalid box bounds raises OrganicMeshError
    bad_return_script = "def build(sdf, m3d, params, box):\n    return 42\n"
    with pytest.raises(OrganicMeshError):
        execute_sdf_script(bad_return_script, {}, _DEFAULT_BOX, resolution=24)

    inverted_box = {**_DEFAULT_BOX, "min": (30.0, -30.0, 0.0), "max": (-30.0, 30.0, 60.0)}
    with pytest.raises(OrganicMeshError):
        execute_sdf_script(sphere_clamp_script, {}, inverted_box, resolution=24)

    assert sys.gettrace() == prev_trace
    assert sys.getrecursionlimit() == prev_limit


def test_concurrent_multithreaded_execute_sdf_script() -> None:
    prev_limit = sys.getrecursionlimit()

    valid_script = """
def build(sdf, m3d, params, box):
    r = float(params.get("r", 12.0))
    return sdf.sphere(r, center=box["center"])
"""
    rec_script = """
def rec(n):
    return rec(n + 1)
def build(sdf, m3d, params, box):
    rec(0)
    return sdf.sphere(10.0)
"""
    loop_script = """
def build(sdf, m3d, params, box):
    x = 0
    for i in range(600):
        for j in range(600):
            x += 1
    return sdf.sphere(10.0)
"""

    def _run_valid(idx: int) -> float:
        man = execute_sdf_script(
            valid_script, {"r": 12.0 + idx}, _DEFAULT_BOX, resolution=28
        )
        _assert_watertight(man)
        return man.volume()

    def _run_violation(script: str) -> bool:
        with pytest.raises(SdfSandboxViolationError):
            execute_sdf_script(script, {}, _DEFAULT_BOX, resolution=24)
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        valid_futs = [pool.submit(_run_valid, i) for i in range(4)]
        viol_futs = [
            pool.submit(_run_violation, rec_script),
            pool.submit(_run_violation, loop_script),
            pool.submit(_run_violation, rec_script),
        ]
        vols = [f.result(timeout=10.0) for f in valid_futs]
        assert all(v > 0.0 for v in vols)
        assert all(f.result(timeout=10.0) is True for f in viol_futs)

    assert sys.getrecursionlimit() == prev_limit


def test_evaluate_sdf_preset_all_four() -> None:
    assert SUPPORTED_SDF_PRESETS == frozenset(
        {"gyroid", "schwarz_p", "diamond_tpms", "spline_tube"}
    )

    bmin = (-30.0, -30.0, 0.0)
    bmax = (30.0, 30.0, 60.0)

    # TPMS presets default to clip_to_box=True
    for preset in ("gyroid", "schwarz_p", "diamond_tpms"):
        man = evaluate_sdf_preset(
            preset,
            {"period_mm": 24.0, "thickness_mm": 4.0},
            bmin,
            bmax,
            resolution=44,
        )
        _assert_watertight(man)
        bb = man.bounding_box()
        assert bb[0] >= bmin[0] - 0.1 and bb[3] <= bmax[0] + 0.1
        assert bb[1] >= bmin[1] - 0.1 and bb[4] <= bmax[1] + 0.1
        assert bb[2] >= bmin[2] - 0.1 and bb[5] <= bmax[2] + 0.1

    # spline_tube with radii + mirror_x
    mirrored_tube = evaluate_sdf_preset(
        "spline_tube",
        {
            "points": [
                [8.0, 0.0, 8.0],
                [18.0, 6.0, 28.0],
                [14.0, -4.0, 50.0],
            ],
            "radii": [5.5, 4.0, 3.0],
            "smooth_k": 1.5,
            "mirror_x": True,
        },
        bmin,
        bmax,
        resolution=44,
    )
    _assert_watertight(mirrored_tube)
    mbb = mirrored_tube.bounding_box()
    assert mbb[0] < -10.0 and mbb[3] > 10.0

    # spline_tube closed loop
    closed_tube = evaluate_sdf_preset(
        "spline_tube",
        {
            "points": [
                [16.0, 0.0, 30.0],
                [0.0, 16.0, 34.0],
                [-16.0, 0.0, 30.0],
                [0.0, -16.0, 26.0],
            ],
            "radius_mm": 4.0,
            "closed": True,
        },
        bmin,
        bmax,
        resolution=44,
    )
    _assert_watertight(closed_tube)

    # Invalid preset raises OrganicMeshError
    with pytest.raises(OrganicMeshError):
        evaluate_sdf_preset("unknown_preset", {}, bmin, bmax, resolution=24)

    # spline_tube with < 2 points raises OrganicMeshError
    with pytest.raises(OrganicMeshError):
        evaluate_sdf_preset(
            "spline_tube",
            {"points": [[0.0, 0.0, 10.0]]},
            bmin,
            bmax,
            resolution=24,
        )

    # spline_tube with > 256 points raises OrganicMeshError
    with pytest.raises(OrganicMeshError):
        evaluate_sdf_preset(
            "spline_tube",
            {"points": [[float(i), 0.0, 10.0] for i in range(300)]},
            bmin,
            bmax,
            resolution=24,
        )

    # spline_tube missing points raises OrganicMeshError
    with pytest.raises(OrganicMeshError):
        evaluate_sdf_preset("spline_tube", {}, bmin, bmax, resolution=24)

    # Non-finite or malformed options raise OrganicMeshError
    for bad_preset, bad_opts in [
        ("gyroid", {"period_mm": float("nan"), "thickness_mm": 3.5}),
        ("gyroid", {"period_mm": 24.0, "thickness_mm": float("inf")}),
        (
            "spline_tube",
            {"points": [[0, 0, 10], [10, 0, 20]], "radius_mm": float("nan")},
        ),
        (
            "spline_tube",
            {"points": [[0, 0, 10], [10, 0, 20]], "smooth_k": float("inf")},
        ),
        (
            "spline_tube",
            {"points": [[0, 0, 10], [10, 0, 20]], "radii": (5.0 for _ in range(2))},
        ),
        (
            "spline_tube",
            {"points": [[0, 0, 10], [10, 0, 20]], "radii": [5.0] * 300},
        ),
        (
            "spline_tube",
            {"points": [[0, 0, 10], [10, 0, 20]], "samples_per_seg": True},
        ),
        (
            "spline_tube",
            {"points": [[0, 0, 10], [10, 0, 20]], "samples_per_seg": float("inf")},
        ),
        (
            "spline_tube",
            {"points": [[0, 0, 10], [10, 0, 20]], "samples_per_seg": float("nan")},
        ),
    ]:
        with pytest.raises(OrganicMeshError):
            evaluate_sdf_preset(bad_preset, bad_opts, bmin, bmax, resolution=24)


def test_sandbox_v2_revolve_stack_z_and_fit_box() -> None:
    box = {
        "min": (-40.0, -40.0, 0.0),
        "max": (40.0, 40.0, 120.0),
        "size": (80.0, 80.0, 120.0),
        "center": (0.0, 0.0, 60.0),
    }
    script = """
def build(sdf, m3d, params, box):
    base = sdf.revolve(
        [(24.0, 0.0), (20.0, 12.0), (14.0, 20.0)],
        smooth_profile=True,
        samples_per_seg=6,
    )
    stem = sdf.loft_sections(
        [
            {"z": 0.0, "circle": 14.0},
            {"z": 35.0, "ellipse": (18.0, 14.0), "offset": (2.0, 0.0), "angle_deg": 15.0},
            {"z": 70.0, "rect": (26.0, 22.0), "radius": 5.0},
        ],
        interp="catmull_rom",
    )
    cap = sdf.extrude_polygon(
        [(-18.0, -14.0), (18.0, -14.0), (22.0, 14.0), (-22.0, 14.0)],
        height=14.0,
        bevel=2.5,
    )
    # Read bounds properties safely
    b = base.bounds
    assert b is not None and b.is_valid
    assert abs(b.z_min - 0.0) < 1e-6
    assert len(b.size) == 3 and len(b.center) == 3
    assert abs(base.z_min - 0.0) < 1e-6
    assert base.z_max > 19.0
    assert len(base.size) == 3 and len(base.center) == 3
    tb = base.tight_bounds(resolution=16)
    assert tb.is_valid

    assembled = sdf.stack_z([base, stem], overlap=2.0, k=3.0, z0=0.0)
    top = cap.sit_on(assembled, overlap=2.0).center_xy()
    sculpture = assembled.union(top, k=2.0).align(z="min", to=(0.0, 0.0, 0.0))
    return sculpture.fit_box(box, margin=2.0, keep_aspect=True, anchor_z="min")
"""
    man = execute_sdf_script(script, {}, box, resolution=48)
    _assert_watertight(man)
    bb = man.bounding_box()
    # Fits cleanly inside box with ~2mm margin (allowing marching cubes / voxel tol)
    assert bb[0] >= box["min"][0] - 0.5
    assert bb[1] >= box["min"][1] - 0.5
    assert bb[2] >= box["min"][2] - 0.5
    assert bb[3] <= box["max"][0] + 0.5
    assert bb[4] <= box["max"][1] + 0.5
    assert bb[5] <= box["max"][2] + 0.5
    # Grounded near z_min + margin = 2.0
    assert abs(bb[2] - 2.0) < 3.5


def test_sandbox_v2_box_none_auto_bounds() -> None:
    auto_script = """
def build(sdf, m3d, params, box):
    assert box is None
    return sdf.revolve([(25.0, 0.0), (35.0, 30.0), (18.0, 70.0)], smooth_profile=True)
"""
    man = execute_sdf_script(auto_script, {}, None, resolution=44)
    _assert_watertight(man)
    bb = man.bounding_box()
    assert bb[2] >= -1.5 and bb[5] <= 71.5
    assert bb[3] - bb[0] > 50.0

    # Hybrid script returning Manifold directly with box=None
    man_script = """
def build(sdf, m3d, params, box):
    shape = sdf.revolve([(20.0, 0.0), (20.0, 40.0)])
    body = sdf.to_manifold(shape, resolution=36)
    bore = m3d.Manifold.cylinder(60.0, 6.0, 6.0, quality=24, center=True).translate((0.0, 0.0, 20.0))
    return body - bore
"""
    man2 = execute_sdf_script(man_script, None, None, resolution=36)
    _assert_watertight(man2)

    # Indexing box["size"] when box=None raises OrganicMeshError instructing --box
    needs_box_script = """
def build(sdf, m3d, params, box):
    sx, sy, sz = box["size"]
    return sdf.box((sx, sy, sz))
"""
    with pytest.raises(OrganicMeshError, match="--box"):
        execute_sdf_script(needs_box_script, {}, None, resolution=24)

    # Reading box.get(...) when box=None also produces the --box guidance
    needs_box_get_script = """
def build(sdf, m3d, params, box):
    sx, sy, sz = box.get("size")
    return sdf.box((sx, sy, sz))
"""
    with pytest.raises(OrganicMeshError, match="--box"):
        execute_sdf_script(needs_box_get_script, {}, None, resolution=24)

    # Unrelated NoneType AttributeError (e.g. gyroid().bounds is None) must NOT be misattributed to --box
    gyroid_bounds_none_script = """
def build(sdf, m3d, params, box):
    _ = sdf.gyroid().bounds.z_min
    return sdf.sphere(10.0)
"""
    with pytest.raises(OrganicMeshError) as exc_gyroid:
        execute_sdf_script(gyroid_bounds_none_script, {}, None, resolution=24)
    assert "--box" not in str(exc_gyroid.value)
    assert "z_min" in str(exc_gyroid.value)

    # Unrelated NoneType subscripting (not referencing 'box') must NOT be misattributed to --box
    unrelated_none_sub_script = """
def build(sdf, m3d, params, box):
    missing = None
    _ = missing[0]
    return sdf.sphere(10.0)
"""
    with pytest.raises(OrganicMeshError) as exc_sub:
        execute_sdf_script(unrelated_none_sub_script, {}, None, resolution=24)
    assert "--box" not in str(exc_sub.value)


def test_sandbox_v2_bounds_and_dos_guards() -> None:
    # 1. Mutating shape.bounds.bmin is rejected
    mutate_bounds_script = """
def build(sdf, m3d, params, box):
    s = sdf.sphere(15.0)
    s.bounds.bmin = (0.0, 0.0, 0.0)
    return s
"""
    with pytest.raises(SdfSandboxViolationError):
        execute_sdf_script(mutate_bounds_script, {}, _DEFAULT_BOX, resolution=24)

    # 2. Referencing Bounds3 directly is forbidden
    raw_bounds_script = """
def build(sdf, m3d, params, box):
    _ = Bounds3((0, 0, 0), (1, 1, 1))
    return sdf.sphere(10.0)
"""
    with pytest.raises(SdfSandboxViolationError):
        execute_sdf_script(raw_bounds_script, {}, _DEFAULT_BOX, resolution=24)

    # 3. revolve profile_rz > 256 points is rejected
    revolve_dos_script = """
def build(sdf, m3d, params, box):
    pts = [(10.0 + (i % 5), float(i)) for i in range(300)]
    return sdf.revolve(pts)
"""
    with pytest.raises(SdfSandboxViolationError):
        execute_sdf_script(revolve_dos_script, {}, _DEFAULT_BOX, resolution=24)

    # 4. loft_sections > 32 sections is rejected
    loft_dos_script = """
def build(sdf, m3d, params, box):
    secs = [{"z": float(i * 2), "circle": 10.0} for i in range(40)]
    return sdf.loft_sections(secs)
"""
    with pytest.raises(SdfSandboxViolationError):
        execute_sdf_script(loft_dos_script, {}, _DEFAULT_BOX, resolution=24)

    # 5. NaN in extrude_polygon raises OrganicMeshError
    nan_extrude_script = """
def build(sdf, m3d, params, box):
    return sdf.extrude_polygon([(0.0, 0.0), (10.0, 0.0), (float("nan"), 10.0)], 20.0)
"""
    with pytest.raises(OrganicMeshError):
        execute_sdf_script(nan_extrude_script, {}, _DEFAULT_BOX, resolution=24)

    # 6. stack_z exceeding _MAX_SDF_NODES raises SdfSandboxViolationError
    stack_dos_script = """
def build(sdf, m3d, params, box):
    chunk = sdf.union_all([sdf.sphere(5.0) for _ in range(100)])
    return sdf.stack_z([chunk for _ in range(15)])
"""
    with pytest.raises(SdfSandboxViolationError):
        execute_sdf_script(stack_dos_script, {}, _DEFAULT_BOX, resolution=24)

    # 7. Calling str.center() still blocked (no regression from allowing .center on SDF3/Bounds3)
    str_center_script = """
def build(sdf, m3d, params, box):
    _ = "abc".center(1000000)
    return sdf.sphere(10.0)
"""
    with pytest.raises(SdfSandboxViolationError):
        execute_sdf_script(str_center_script, {}, _DEFAULT_BOX, resolution=24)

    # 8. tight_bounds clamps resolution <= 32 cleanly without hanging, and internal _bounds is blocked
    tight_script = """
def build(sdf, m3d, params, box):
    s = sdf.sphere(15.0, center=(0.0, 0.0, 30.0))
    tb = s.tight_bounds(resolution=5000)
    assert tb.is_valid
    assert len(tb.bmin) == 3 and len(tb.bmax) == 3
    return s
"""
    t0 = time.perf_counter()
    man = execute_sdf_script(tight_script, {}, _DEFAULT_BOX, resolution=24)
    assert time.perf_counter() - t0 < 2.0
    _assert_watertight(man)

    leak_bounds_script = """
def build(sdf, m3d, params, box):
    s = sdf.sphere(15.0)
    _ = s.bounds._bounds
    return s
"""
    with pytest.raises(SdfSandboxViolationError):
        execute_sdf_script(leak_bounds_script, {}, _DEFAULT_BOX, resolution=24)

    # 9. Global _MAX_TIGHT_BOUNDS_CALLS (16) cap persists across chaining and distinct shapes
    tight_16_ok_script = """
def build(sdf, m3d, params, box):
    s = sdf.sphere(15.0, center=(0.0, 0.0, 30.0))
    for i in range(16):
        s = s.translate((0.01, 0.0, 0.0))
        tb = s.tight_bounds(resolution=8)
        assert tb.is_valid
    return s
"""
    man_tb16 = execute_sdf_script(tight_16_ok_script, {}, _DEFAULT_BOX, resolution=24)
    _assert_watertight(man_tb16)

    tight_17_chained_script = """
def build(sdf, m3d, params, box):
    s = sdf.sphere(15.0, center=(0.0, 0.0, 30.0))
    for i in range(17):
        s = s.translate((0.01, 0.0, 0.0))
        _ = s.tight_bounds(resolution=8)
    return s
"""
    with pytest.raises(SdfSandboxViolationError, match="tight_bounds"):
        execute_sdf_script(tight_17_chained_script, {}, _DEFAULT_BOX, resolution=24)

    tight_17_mixed_script = """
def build(sdf, m3d, params, box):
    s = sdf.sphere(15.0, center=(0.0, 0.0, 30.0))
    for i in range(9):
        _ = s.tight_bounds(resolution=8)
    for i in range(8):
        b = sdf.box((10.0, 10.0, 10.0)).rotate(15.0, "z")
        _ = b.tight_bounds(resolution=8)
    return s
"""
    with pytest.raises(SdfSandboxViolationError, match="tight_bounds"):
        execute_sdf_script(tight_17_mixed_script, {}, _DEFAULT_BOX, resolution=24)

    # 10. Full polygon edge cost accounting in revolve, extrude_polygon, and loft_sections
    revolve_cost_script = """
def build(sdf, m3d, params, box):
    pts = [(12.0 + (i % 3), float(i)) for i in range(60)]
    r = sdf.revolve(pts, smooth_profile=True, samples_per_seg=6)
    return r.union(r).union(r)
"""
    with pytest.raises(SdfSandboxViolationError, match="expression graph cost"):
        execute_sdf_script(revolve_cost_script, {}, _DEFAULT_BOX, resolution=24)

    extrude_cost_script = """
import math
def build(sdf, m3d, params, box):
    pts = [(20.0 * math.cos(2.0 * math.pi * i / 200), 20.0 * math.sin(2.0 * math.pi * i / 200)) for i in range(200)]
    p = sdf.extrude_polygon(pts, height=10.0)
    return sdf.union_all([p, p, p, p, p, p])
"""
    with pytest.raises(SdfSandboxViolationError, match="expression cost"):
        execute_sdf_script(extrude_cost_script, {}, _DEFAULT_BOX, resolution=24)

    loft_cost_script = """
import math
def build(sdf, m3d, params, box):
    pts = [(15.0 * math.cos(2.0 * math.pi * i / 200), 15.0 * math.sin(2.0 * math.pi * i / 200)) for i in range(200)]
    secs = [{"z": float(k * 10), "polygon": pts} for k in range(6)]
    return sdf.loft_sections(secs)
"""
    with pytest.raises(SdfSandboxViolationError, match="expression cost"):
        execute_sdf_script(loft_cost_script, {}, _DEFAULT_BOX, resolution=24)

