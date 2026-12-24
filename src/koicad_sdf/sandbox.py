"""Hardened in-process AST/trace sandbox and declarative presets for ``koicad_sdf``."""

from __future__ import annotations

import ast
import builtins
import copy
import math
import re
import sys
import time
import typing
from typing import Any, Mapping, Sequence

import manifold3d as m3d
import numpy as np

from .bounds import Bounds3
from .mesh_engine import OrganicMeshError, sdf_to_manifold, sdf_to_manifold_with_stats
from .primitives import (
    Align,
    GridLocations,
    LocationSet,
    Locations,
    Part,
    PolarLocations,
    Pos,
    Rot,
    SDF3,
    Transform,
    _exceeds_polar_sector,
    _normalize_align,
    _shape_face_center,
    box,
    capped_cone,
    capsule,
    cylinder,
    diamond_tpms,
    ellipsoid,
    gyroid,
    plane,
    rounded_box,
    schwarz_p,
    slab,
    smooth_diff,
    smooth_intersect,
    smooth_union,
    sphere,
    spline_tube,
    stack,
    stack_z,
    tapered_capsule,
    torus,
    union_all,
)
from .profiles import extrude_polygon, loft_sections, revolve

__all__ = [
    "ALLOWED_SDF_IMPORTS",
    "SUPPORTED_SDF_PRESETS",
    "SdfSandboxViolationError",
    "evaluate_sdf_preset",
    "execute_sdf_script",
    "execute_sdf_script_with_stats",
    "validate_sdf_script_ast",
]

_SCRIPT_FILENAME = "<koicad_sdf_script>"
_MAX_SCRIPT_BYTES = 32_768
_MAX_RANGE_LENGTH = 2_048
_MAX_TRACE_STEPS = 200_000
_MAX_RECURSION_DEPTH = 64
_MAX_CIRCULAR_QUALITY = 128
_MAX_EXTRUDE_DIVISIONS = 256
_MAX_COLLECTION_ITEMS = 4_096
_MAX_BOOLEAN_BATCH = 256
_MAX_SPLINE_POINTS = 256
_MAX_SPLINE_SAMPLES_PER_SEG = 32
_MAX_PROFILE_POINTS = 256
_MAX_PROFILE_SAMPLES_PER_SEG = 32
_MAX_LOFT_SECTIONS = 32
_MAX_TIGHT_BOUNDS_RES = 32
_MAX_TIGHT_BOUNDS_CALLS = 16
_MAX_UNION_SHAPES = 256
_MAX_SDF_NODES = 1_024
_MAX_TO_MANIFOLD_CALLS = 16
_MAX_RESOLUTION = 256
_MIN_RESOLUTION = 12
_MAX_INT_BITS = 4_096
_MAX_POW_EXPONENT = 10_000
_MAX_FORMAT_WIDTH = 64
_MAX_FORMAT_SPEC_LEN = 32
_MAX_FSTRING_PARTS = 64
_DEFAULT_TIMEOUT_S = 15.0

_FORMAT_NUMBER_RE = re.compile(r"\d+")
_BOX_IDENT_RE = re.compile(r"\bbox\b")
_BOX_MAPPING_ATTRS: frozenset[str] = frozenset(
    {"get", "keys", "values", "items", "__getitem__"}
)

ALLOWED_SDF_IMPORTS: frozenset[str] = frozenset({"math", "typing"})

SUPPORTED_SDF_PRESETS: frozenset[str] = frozenset(
    {"gyroid", "schwarz_p", "diamond_tpms", "spline_tube"}
)

_TPMS_PRESETS: frozenset[str] = frozenset({"gyroid", "schwarz_p", "diamond_tpms"})

_OPTIONAL_FORBIDDEN_NODE_NAMES: tuple[str, ...] = (
    "TypeAlias",
    "TryStar",
    "TypeVar",
    "ParamSpec",
    "TypeVarTuple",
)

_FORBIDDEN_NODE_TYPES: tuple[type[ast.AST], ...] = (
    ast.While,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Yield,
    ast.YieldFrom,
    ast.Await,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Match,
    ast.LShift,
    *(
        node_cls
        for _name in _OPTIONAL_FORBIDDEN_NODE_NAMES
        if (node_cls := getattr(ast, _name, None)) is not None
    ),
)

_FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "open",
        "compile",
        "__import__",
        "breakpoint",
        "input",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "dir",
        "help",
        "memoryview",
        "bytes",
        "bytearray",
        "slice",
        "type",
        "object",
        "isinstance",
        "issubclass",
        "format",
        "BaseException",
        "BaseExceptionGroup",
        "ExceptionGroup",
        "KeyboardInterrupt",
        "SystemExit",
        "GeneratorExit",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__subclasses__",
        "__globals__",
        "__code__",
        "__closure__",
        "__build_class__",
        "SDF3",
        "Bounds3",
    }
)

_FORBIDDEN_ATTRIBUTES: frozenset[str] = frozenset(
    {
        # Frame / generator / coroutine / traceback / code introspection
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "ag_await",
        "f_back",
        "f_builtins",
        "f_globals",
        "f_locals",
        "f_code",
        "tb_frame",
        "tb_next",
        "func_globals",
        "func_code",
        "func_closure",
        # Type / bytes / string-OOM / container-growth / NumPy / Manifold / SDF escape or DoS surface
        "mro",
        "encode",
        "to_bytes",
        "from_bytes",
        "zfill",
        "ljust",
        "rjust",
        "expandtabs",
        "replace",
        "join",
        "extend",
        "tofile",
        "dump",
        "dumps",
        "fromfile",
        "ctypes",
        "level_set",
        "from_mesh",
        "with_context",
        "with_precision",
        "to_mesh",
        "to_mesh64",
        "to_polygons",
        "warp",
        "warp_batch",
        "set_properties",
        "refine",
        "refine_to_length",
        "refine_to_tolerance",
        "minkowski_sum",
        "minkowski_difference",
        "save_to_file",
        "write_obj",
        "format",
        "format_map",
        "SDF3",
        "Bounds3",
        "compose",
        "smooth",
        "FillRule",
    }
)

_SAFE_BUILTIN_NAMES: tuple[str, ...] = (
    "abs",
    "all",
    "any",
    "bool",
    "callable",
    "chr",
    "complex",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "hash",
    "hex",
    "int",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "oct",
    "ord",
    "reversed",
    "round",
    "set",
    "sorted",
    "tuple",
    "zip",
    "Exception",
    "ValueError",
    "TypeError",
    "KeyError",
    "IndexError",
    "RuntimeError",
    "ZeroDivisionError",
    "ArithmeticError",
    "AssertionError",
    "NotImplementedError",
    "StopIteration",
    "True",
    "False",
    "None",
)

_SAFE_TYPING_EXPORTS: tuple[str, ...] = (
    "Any",
    "Callable",
    "Dict",
    "Final",
    "Iterable",
    "List",
    "Literal",
    "Mapping",
    "Optional",
    "Sequence",
    "Set",
    "Tuple",
    "TypeAlias",
    "Union",
    "cast",
)

_BLOCKED_MATH_EXPORTS: frozenset[str] = frozenset(
    {"factorial", "comb", "perm", "prod", "lcm", "sumprod"}
)


class SdfSandboxViolationError(ValueError):
    """Raised when an SDF script violates AST, namespace, or runtime sandbox rules."""


class _SandboxAbort(BaseException):
    """Internal un-catchable abort raised by runtime sandbox guards."""


class _ReadOnlyProxy:
    """Base mixin blocking attribute mutation and deletion on sandbox proxies."""

    __slots__ = ()

    def __setattr__(self, name: str, value: Any) -> None:
        raise _SandboxAbort(
            f"Mutation of read-only sandbox object attribute {name!r} is not allowed"
        )

    def __delattr__(self, name: str) -> None:
        raise _SandboxAbort(
            f"Deletion of read-only sandbox object attribute {name!r} is not allowed"
        )


class _SafeModuleProxy(_ReadOnlyProxy):
    """Read-only proxy exposing a strictly whitelisted subset of a stdlib module."""

    __slots__ = ("_mod_name", "_exports")

    def __init__(self, mod_name: str, exports: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_mod_name", mod_name)
        object.__setattr__(self, "_exports", dict(exports))

    def __getattr__(self, name: str) -> Any:
        exports = object.__getattribute__(self, "_exports")
        if name in exports:
            return exports[name]
        mod_name = object.__getattribute__(self, "_mod_name")
        raise _SandboxAbort(
            f"Access to {mod_name}.{name!r} is not allowed in SDF sandbox"
        )


_SAFE_TYPING_PROXY = _SafeModuleProxy(
    "typing",
    {name: getattr(typing, name) for name in _SAFE_TYPING_EXPORTS if hasattr(typing, name)},
)

_SAFE_MATH_PROXY = _SafeModuleProxy(
    "math",
    {
        name: getattr(math, name)
        for name in dir(math)
        if not name.startswith("_") and name not in _BLOCKED_MATH_EXPORTS
    },
)

_SAFE_MODULES: dict[str, _SafeModuleProxy] = {
    "math": _SAFE_MATH_PROXY,
    "typing": _SAFE_TYPING_PROXY,
}


# ---------------------------------------------------------------------------
# AST Validation & Operator Rewriting
# ---------------------------------------------------------------------------


def _check_format_spec(node: ast.FormattedValue) -> None:
    spec = node.format_spec
    if spec is None:
        return
    if not isinstance(spec, ast.JoinedStr):
        raise SdfSandboxViolationError("Unsupported format specification in f-string")
    parts: list[str] = []
    for item in spec.values:
        if not isinstance(item, ast.Constant) or not isinstance(item.value, str):
            raise SdfSandboxViolationError(
                "Dynamic format specifications in f-strings are not allowed in SDF scripts"
            )
        parts.append(item.value)
    spec_text = "".join(parts)
    if len(spec_text) > _MAX_FORMAT_SPEC_LEN:
        raise SdfSandboxViolationError(
            f"f-string format specification exceeds maximum length ({_MAX_FORMAT_SPEC_LEN})"
        )
    for match in _FORMAT_NUMBER_RE.finditer(spec_text):
        if int(match.group(0)) > _MAX_FORMAT_WIDTH:
            raise SdfSandboxViolationError(
                f"f-string format width/precision {match.group(0)} exceeds sandbox limit ({_MAX_FORMAT_WIDTH})"
            )


def _check_identifier(name: str, *, kind: str) -> None:
    if name.startswith("__") or name in _FORBIDDEN_NAMES:
        raise SdfSandboxViolationError(
            f"{kind} {name!r} is not allowed in SDF scripts"
        )


def validate_sdf_script_ast(script: str) -> ast.Module:
    """Validate an organic SDF/Manifold script against the strict AST whitelist."""
    if not isinstance(script, str):
        raise SdfSandboxViolationError("SDF script must be a string")
    raw_bytes = script.encode("utf-8")
    if len(raw_bytes) > _MAX_SCRIPT_BYTES:
        raise SdfSandboxViolationError(
            f"SDF script exceeds maximum size of {_MAX_SCRIPT_BYTES} bytes ({len(raw_bytes)} bytes)"
        )

    try:
        tree = ast.parse(script, filename=_SCRIPT_FILENAME)
    except SyntaxError as exc:
        raise SdfSandboxViolationError(f"Syntax error in SDF script: {exc}") from exc

    has_build = any(
        isinstance(stmt, ast.FunctionDef) and stmt.name == "build"
        for stmt in tree.body
    )
    if not has_build:
        raise SdfSandboxViolationError(
            "SDF script must define a top-level 'def build(sdf, m3d, params, box):' function"
        )

    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise SdfSandboxViolationError(
                f"Construct {type(node).__name__!r} is not allowed in SDF scripts"
            )
        if isinstance(node, ast.Constant) and isinstance(node.value, (bytes, bytearray)):
            raise SdfSandboxViolationError(
                "bytes literals are not allowed in SDF scripts"
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_SDF_IMPORTS:
                    raise SdfSandboxViolationError(
                        f"Import of {alias.name!r} is not allowed; permitted modules: {sorted(ALLOWED_SDF_IMPORTS)}"
                    )
                if alias.asname:
                    _check_identifier(alias.asname, kind="Import alias")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise SdfSandboxViolationError(
                    "Relative imports are not allowed in SDF scripts"
                )
            if node.module not in ALLOWED_SDF_IMPORTS:
                raise SdfSandboxViolationError(
                    f"Import from {node.module!r} is not allowed; permitted modules: {sorted(ALLOWED_SDF_IMPORTS)}"
                )
            proxy = _SAFE_MODULES[node.module]
            exports = object.__getattribute__(proxy, "_exports")
            for alias in node.names:
                if alias.name == "*":
                    raise SdfSandboxViolationError(
                        f"Wildcard import from {node.module!r} is not allowed in SDF scripts"
                    )
                if alias.name.startswith("_") or alias.name not in exports:
                    raise SdfSandboxViolationError(
                        f"Import of {alias.name!r} from {node.module!r} is not allowed"
                    )
                if alias.asname:
                    _check_identifier(alias.asname, kind="Import alias")
        elif isinstance(node, ast.Attribute):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                raise SdfSandboxViolationError(
                    f"Mutation or deletion of attribute {node.attr!r} is not allowed in SDF scripts"
                )
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRIBUTES:
                raise SdfSandboxViolationError(
                    f"Access to forbidden attribute {node.attr!r} is not allowed"
                )
        elif isinstance(node, ast.Subscript):
            if isinstance(node.ctx, (ast.Store, ast.Del)) and any(
                isinstance(sub, ast.Slice) for sub in ast.walk(node.slice)
            ):
                raise SdfSandboxViolationError(
                    "Slice assignment or deletion is not allowed in SDF scripts"
                )
        elif isinstance(node, ast.Name):
            _check_identifier(node.id, kind="Reference to forbidden identifier")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                _check_identifier(node.func.id, kind="Call to forbidden builtin")
        elif isinstance(node, ast.FunctionDef):
            _check_identifier(node.name, kind="Function name")
        elif isinstance(node, ast.arg):
            _check_identifier(node.arg, kind="Parameter name")
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                raise SdfSandboxViolationError(
                    "Bare 'except:' is not allowed in SDF scripts"
                )
            if node.name:
                _check_identifier(node.name, kind="Exception handler name")
        elif isinstance(node, ast.Global):
            for name in node.names:
                _check_identifier(name, kind="Global name")
        elif isinstance(node, ast.Nonlocal):
            for name in node.names:
                _check_identifier(name, kind="Nonlocal name")
        elif isinstance(node, ast.keyword):
            if node.arg:
                _check_identifier(node.arg, kind="Keyword argument name")
        elif isinstance(node, ast.FormattedValue):
            _check_format_spec(node)
        elif isinstance(node, ast.JoinedStr):
            if len(node.values) > _MAX_FSTRING_PARTS:
                raise SdfSandboxViolationError(
                    f"f-string exceeds maximum component count ({_MAX_FSTRING_PARTS})"
                )

    return tree


class _SandboxOpRewriter(ast.NodeTransformer):
    """Rewrite potentially unbounded operators and literals to sandbox-guarded helpers."""

    _BINOP_HELPERS: dict[type[ast.operator], str] = {
        ast.Pow: "__sdf_pow__",
        ast.Mult: "__sdf_mul__",
        ast.Add: "__sdf_add__",
        ast.Sub: "__sdf_sub__",
        ast.Mod: "__sdf_mod__",
    }

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        helper = self._BINOP_HELPERS.get(type(node.op))
        if helper is None:
            return node
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id=helper, ctx=ast.Load()),
                args=[node.left, node.right],
                keywords=[],
            ),
            node,
        )

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        helper = self._BINOP_HELPERS.get(type(node.op))
        if helper is None:
            return node
        if isinstance(node.target, ast.Name):
            load_target = ast.copy_location(
                ast.Name(id=node.target.id, ctx=ast.Load()),
                node.target,
            )
            call = ast.copy_location(
                ast.Call(
                    func=ast.Name(id=helper, ctx=ast.Load()),
                    args=[load_target, node.value],
                    keywords=[],
                ),
                node,
            )
            return ast.copy_location(
                ast.Assign(targets=[node.target], value=call),
                node,
            )
        if isinstance(node.target, ast.Subscript):
            call = ast.copy_location(
                ast.Call(
                    func=ast.Name(id="__sdf_aug_item__", ctx=ast.Load()),
                    args=[
                        node.target.value,
                        node.target.slice,
                        node.value,
                        ast.Constant(value=helper),
                    ],
                    keywords=[],
                ),
                node,
            )
            return ast.copy_location(ast.Expr(value=call), node)
        return node

    def visit_FormattedValue(self, node: ast.FormattedValue) -> ast.AST:
        # Guard operand against exponential container repr/str while keeping format_spec as JoinedStr
        val = self.visit(node.value)
        node.value = ast.copy_location(
            ast.Call(
                func=ast.Name(id="__sdf_fval__", ctx=ast.Load()),
                args=[val],
                keywords=[],
            ),
            node.value,
        )
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if node.attr == "translate":
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="__sdf_get_translate__", ctx=ast.Load()),
                    args=[node.value],
                    keywords=[],
                ),
                node,
            )
        if node.attr == "center":
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="__sdf_get_center__", ctx=ast.Load()),
                    args=[node.value],
                    keywords=[],
                ),
                node,
            )
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        has_starred = any(isinstance(a, ast.Starred) for a in node.args)
        has_kw_unpack = any(kw.arg is None for kw in node.keywords)
        if not (has_starred or has_kw_unpack):
            self.generic_visit(node)
            return node

        func_expr = self.visit(node.func)
        arg_pairs: list[ast.expr] = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                arg_pairs.append(
                    ast.Tuple(
                        elts=[ast.Constant(value=True), self.visit(arg.value)],
                        ctx=ast.Load(),
                    )
                )
            else:
                arg_pairs.append(
                    ast.Tuple(
                        elts=[ast.Constant(value=False), self.visit(arg)],
                        ctx=ast.Load(),
                    )
                )

        kw_pairs: list[ast.expr] = []
        for kw in node.keywords:
            kw_pairs.append(
                ast.Tuple(
                    elts=[ast.Constant(value=kw.arg), self.visit(kw.value)],
                    ctx=ast.Load(),
                )
            )

        return ast.copy_location(
            ast.Call(
                func=ast.Name(id="__sdf_call__", ctx=ast.Load()),
                args=[
                    func_expr,
                    ast.List(elts=arg_pairs, ctx=ast.Load()),
                    ast.List(elts=kw_pairs, ctx=ast.Load()),
                ],
                keywords=[],
            ),
            node,
        )

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.AST:
        self.generic_visit(node)
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id="__sdf_fstr__", ctx=ast.Load()),
                args=[node],
                keywords=[],
            ),
            node,
        )

    def _rewrite_starred_seq(
        self,
        node: ast.List | ast.Tuple | ast.Set,
        kind: str,
    ) -> ast.AST:
        if isinstance(node, (ast.List, ast.Tuple)) and not isinstance(
            node.ctx, ast.Load
        ):
            self.generic_visit(node)
            return node
        if not any(isinstance(elt, ast.Starred) for elt in node.elts):
            self.generic_visit(node)
            return node

        pairs: list[ast.expr] = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                val = self.visit(elt.value)
                pairs.append(
                    ast.Tuple(
                        elts=[ast.Constant(value=True), val], ctx=ast.Load()
                    )
                )
            else:
                val = self.visit(elt)
                pairs.append(
                    ast.Tuple(
                        elts=[ast.Constant(value=False), val], ctx=ast.Load()
                    )
                )
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id="__sdf_build_seq__", ctx=ast.Load()),
                args=[
                    ast.Constant(value=kind),
                    ast.List(elts=pairs, ctx=ast.Load()),
                ],
                keywords=[],
            ),
            node,
        )

    def visit_List(self, node: ast.List) -> ast.AST:
        return self._rewrite_starred_seq(node, "list")

    def visit_Tuple(self, node: ast.Tuple) -> ast.AST:
        return self._rewrite_starred_seq(node, "tuple")

    def visit_Set(self, node: ast.Set) -> ast.AST:
        return self._rewrite_starred_seq(node, "set")


# ---------------------------------------------------------------------------
# Guarded Operators & Restricted Builtins
# ---------------------------------------------------------------------------


def _safe_pow(a: Any, b: Any, mod: Any = None) -> Any:
    if mod is not None:
        if (
            isinstance(a, int)
            and isinstance(b, int)
            and isinstance(mod, int)
            and not isinstance(a, bool)
            and not isinstance(b, bool)
            and not isinstance(mod, bool)
        ):
            if (
                abs(a).bit_length() > _MAX_INT_BITS
                or abs(mod).bit_length() > _MAX_INT_BITS
                or abs(b) > _MAX_POW_EXPONENT
            ):
                raise _SandboxAbort(
                    "Modular exponentiation exceeds sandbox magnitude limit"
                )
        return builtins.pow(a, b, mod)

    if isinstance(b, (int, float)) and not isinstance(b, bool):
        if abs(b) > _MAX_POW_EXPONENT:
            raise _SandboxAbort(
                f"Exponent {b} exceeds sandbox limit ({_MAX_POW_EXPONENT})"
            )
    if (
        isinstance(a, int)
        and isinstance(b, int)
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        if b > 0 and abs(a) > 1:
            est_bits = b * abs(a).bit_length()
            if est_bits > _MAX_INT_BITS:
                raise _SandboxAbort(
                    "Integer exponentiation result exceeds sandbox bit-length limit"
                )
    elif isinstance(a, complex) or isinstance(b, complex):
        if isinstance(b, (int, float)) and abs(b) > 64:
            raise _SandboxAbort("Complex exponentiation exceeds sandbox limit")
    return a**b


def _safe_mul(a: Any, b: Any) -> Any:
    if isinstance(a, (str, bytes, bytearray, list, tuple)) and isinstance(b, int):
        if b > 0 and len(a) * b > _MAX_COLLECTION_ITEMS:
            raise _SandboxAbort(
                f"Sequence/string repetition exceeds sandbox limit ({_MAX_COLLECTION_ITEMS})"
            )
    elif isinstance(b, (str, bytes, bytearray, list, tuple)) and isinstance(a, int):
        if a > 0 and len(b) * a > _MAX_COLLECTION_ITEMS:
            raise _SandboxAbort(
                f"Sequence/string repetition exceeds sandbox limit ({_MAX_COLLECTION_ITEMS})"
            )
    elif (
        isinstance(a, int)
        and isinstance(b, int)
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        if (
            a != 0
            and b != 0
            and (abs(a).bit_length() + abs(b).bit_length()) > _MAX_INT_BITS
        ):
            raise _SandboxAbort(
                "Integer multiplication result exceeds sandbox bit-length limit"
            )
    return a * b


def _safe_add(a: Any, b: Any) -> Any:
    if isinstance(a, (str, bytes, bytearray, list, tuple)) and isinstance(
        b, (str, bytes, bytearray, list, tuple)
    ):
        if len(a) + len(b) > _MAX_COLLECTION_ITEMS:
            raise _SandboxAbort(
                f"Sequence/string concatenation exceeds sandbox limit ({_MAX_COLLECTION_ITEMS})"
            )
    elif (
        isinstance(a, int)
        and isinstance(b, int)
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        if max(abs(a).bit_length(), abs(b).bit_length()) + 1 > _MAX_INT_BITS:
            raise _SandboxAbort(
                "Integer addition result exceeds sandbox bit-length limit"
            )
    return a + b


def _safe_sub(a: Any, b: Any) -> Any:
    if (
        isinstance(a, int)
        and isinstance(b, int)
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        if max(abs(a).bit_length(), abs(b).bit_length()) + 1 > _MAX_INT_BITS:
            raise _SandboxAbort(
                "Integer subtraction result exceeds sandbox bit-length limit"
            )
    return a - b


def _safe_mod(a: Any, b: Any) -> Any:
    if isinstance(a, (str, bytes, bytearray)):
        raise _SandboxAbort("String/bytes '%' formatting is not allowed in SDF sandbox")
    return a % b


_REPR_MAX_CHARS = 4_096
_REPR_MAX_NODES = 256
_REPR_MAX_DEPTH = 4
_REPR_MAX_ITEMS = 32
_REPR_MAX_STR = 256


def _bounded_repr(
    obj: Any,
    *,
    max_chars: int = _REPR_MAX_CHARS,
    max_nodes: int = _REPR_MAX_NODES,
    max_depth: int = _REPR_MAX_DEPTH,
    max_items: int = _REPR_MAX_ITEMS,
    max_str: int = _REPR_MAX_STR,
) -> str:
    """Cumulative char/node-bounded repr that never invokes raw repr() on unknown containers."""
    nodes = 0
    chars = 0

    def _emit_seq(
        seq: Any,
        open_ch: str,
        close_ch: str,
        depth: int,
        *,
        single_comma: bool = False,
    ) -> str:
        nonlocal chars
        parts: list[str] = []
        truncated = False
        for idx, item in enumerate(seq):
            if idx >= max_items or nodes >= max_nodes or chars >= max_chars:
                truncated = True
                break
            parts.append(_emit(item, depth))
            chars += 2
        if truncated:
            parts.append("...")
        if single_comma and len(parts) == 1 and not truncated:
            body = parts[0] + ","
        else:
            body = ", ".join(parts)
        res = f"{open_ch}{body}{close_ch}"
        chars += len(open_ch) + len(close_ch)
        return res

    def _emit(val: Any, depth: int) -> str:
        nonlocal nodes, chars
        nodes += 1
        if nodes > max_nodes or chars >= max_chars:
            chars += 3
            return "..."

        if val is None or isinstance(val, bool):
            s = builtins.repr(val)
            chars += len(s)
            return s
        if isinstance(val, int):
            if abs(val).bit_length() > 256:
                s = f"<int:{abs(val).bit_length()}b>"
            else:
                s = builtins.repr(val)
            chars += len(s)
            return s
        if isinstance(val, (float, complex)):
            s = builtins.repr(val)
            chars += len(s)
            return s
        if isinstance(val, str):
            snippet = val if len(val) <= max_str else (val[:max_str] + "...")
            s = builtins.repr(snippet)
            if len(s) > max_str + 8:
                s = s[: max_str + 5] + "..."
            chars += len(s)
            return s

        if depth >= max_depth:
            chars += 3
            return "..."

        if isinstance(val, BaseException):
            prefix = f"{type(val).__name__}"
            chars += len(prefix)
            return prefix + _emit_seq(val.args, "(", ")", depth + 1)
        if isinstance(val, list):
            return _emit_seq(val, "[", "]", depth + 1)
        if isinstance(val, tuple):
            return _emit_seq(val, "(", ")", depth + 1, single_comma=True)
        if isinstance(val, set):
            if not val:
                chars += 5
                return "set()"
            return _emit_seq(val, "{", "}", depth + 1)
        if isinstance(val, frozenset):
            if not val:
                chars += 11
                return "frozenset()"
            chars += 11
            return f"frozenset({_emit_seq(val, '{', '}', depth + 1)})"
        if isinstance(val, dict):
            parts: list[str] = []
            truncated = False
            for idx, (k, v) in enumerate(val.items()):
                if idx >= max_items or nodes >= max_nodes or chars >= max_chars:
                    truncated = True
                    break
                ks = _emit(k, depth + 1)
                vs = _emit(v, depth + 1)
                parts.append(f"{ks}: {vs}")
                chars += 4
            if truncated:
                parts.append("...")
            res = "{" + ", ".join(parts) + "}"
            chars += 2
            return res

        s = f"<{type(val).__name__}>"
        chars += len(s)
        return s

    out = _emit(obj, 0)
    if len(out) > max_chars:
        return out[: max_chars - 3] + "..."
    return out


def _safe_repr(obj: Any) -> str:
    return _bounded_repr(obj)


def _safe_str(*args: Any) -> str:
    if len(args) == 0:
        return ""
    if len(args) > 1:
        raise _SandboxAbort(
            "Multi-argument str() is not allowed in SDF sandbox"
        )
    obj = args[0]
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (int, float, bool, complex)) or obj is None:
        return builtins.str(obj)
    return _bounded_repr(obj)


def _safe_fval(obj: Any) -> Any:
    if isinstance(obj, (int, float, bool, complex, str)) or obj is None:
        return obj
    return _bounded_repr(obj)


def _safe_print(*args: Any, sep: str = " ", end: str = "\n") -> None:
    if not isinstance(sep, str) or not isinstance(end, str):
        raise _SandboxAbort("print() sep and end must be strings")
    if len(args) > _MAX_COLLECTION_ITEMS:
        raise _SandboxAbort(
            f"print() argument count exceeds sandbox limit ({_MAX_COLLECTION_ITEMS})"
        )
    rendered = sep.join(_safe_str(a) for a in args)
    if len(rendered) > _MAX_COLLECTION_ITEMS:
        rendered = rendered[:_MAX_COLLECTION_ITEMS]
    builtins.print(rendered, end=end)


def _safe_get_translate(obj: Any) -> Any:
    if isinstance(obj, (str, bytes, bytearray)):
        raise _SandboxAbort(
            "str/bytes .translate is not allowed in SDF sandbox"
        )
    if not isinstance(obj, (_SafeSDF3, _SafeManifold, _SafeCrossSection)):
        raise _SandboxAbort(
            f".translate is only allowed on SDF3, Manifold, or CrossSection, got {type(obj).__name__}"
        )
    return obj.translate


def _safe_get_center(obj: Any) -> Any:
    if isinstance(obj, (str, bytes, bytearray)):
        raise _SandboxAbort(
            "str/bytes .center is not allowed in SDF sandbox"
        )
    if not isinstance(obj, (_SafeSDF3, _SafeBounds3)):
        raise _SandboxAbort(
            f".center is only allowed on SDF3 or Bounds3, got {type(obj).__name__}"
        )
    return obj.center


def _safe_call(
    func: Any,
    arg_parts: list[tuple[bool, Any]],
    kw_parts: list[tuple[str | None, Any]],
) -> Any:
    pos_args: list[Any] = []
    for is_star, val in arg_parts:
        if is_star:
            for item in val:
                if len(pos_args) >= _MAX_COLLECTION_ITEMS:
                    raise _SandboxAbort(
                        f"Call argument unpacking exceeds sandbox limit ({_MAX_COLLECTION_ITEMS})"
                    )
                pos_args.append(item)
        else:
            if len(pos_args) >= _MAX_COLLECTION_ITEMS:
                raise _SandboxAbort(
                    f"Call argument count exceeds sandbox limit ({_MAX_COLLECTION_ITEMS})"
                )
            pos_args.append(val)

    kw_args: dict[str, Any] = {}
    for key, val in kw_parts:
        if key is None:
            if not isinstance(val, Mapping):
                raise TypeError(
                    f"argument after ** must be a mapping, not {type(val).__name__}"
                )
            for k, v in val.items():
                if not isinstance(k, str):
                    raise TypeError("keywords must be strings")
                if k.startswith("__") or k in _FORBIDDEN_NAMES:
                    raise _SandboxAbort(
                        f"Keyword argument {k!r} is not allowed in SDF sandbox"
                    )
                if k in kw_args:
                    raise TypeError(f"got multiple values for keyword argument {k!r}")
                if len(pos_args) + len(kw_args) >= _MAX_COLLECTION_ITEMS:
                    raise _SandboxAbort(
                        f"Call keyword unpacking exceeds sandbox limit ({_MAX_COLLECTION_ITEMS})"
                    )
                kw_args[k] = v
        else:
            if key in kw_args:
                raise TypeError(f"got multiple values for keyword argument {key!r}")
            if len(pos_args) + len(kw_args) >= _MAX_COLLECTION_ITEMS:
                raise _SandboxAbort(
                    f"Call argument count exceeds sandbox limit ({_MAX_COLLECTION_ITEMS})"
                )
            kw_args[key] = val

    return func(*pos_args, **kw_args)


def _safe_fstr(val: str) -> str:
    if len(val) > _MAX_COLLECTION_ITEMS:
        raise _SandboxAbort(
            f"f-string output length {len(val)} exceeds sandbox limit ({_MAX_COLLECTION_ITEMS})"
        )
    return val


def _safe_build_seq(kind: str, parts: list[tuple[bool, Any]]) -> Any:
    out: list[Any] = []
    for is_star, val in parts:
        if is_star:
            for item in val:
                if len(out) >= _MAX_COLLECTION_ITEMS:
                    raise _SandboxAbort(
                        f"Starred {kind} literal exceeds sandbox limit ({_MAX_COLLECTION_ITEMS})"
                    )
                out.append(item)
        else:
            if len(out) >= _MAX_COLLECTION_ITEMS:
                raise _SandboxAbort(
                    f"Starred {kind} literal exceeds sandbox limit ({_MAX_COLLECTION_ITEMS})"
                )
            out.append(val)
    if kind == "tuple":
        return tuple(out)
    if kind == "set":
        return set(out)
    return out


def _safe_aug_item(obj: Any, idx: Any, value: Any, helper_name: str) -> None:
    helpers = {
        "__sdf_pow__": _safe_pow,
        "__sdf_mul__": _safe_mul,
        "__sdf_add__": _safe_add,
        "__sdf_sub__": _safe_sub,
        "__sdf_mod__": _safe_mod,
    }
    obj[idx] = helpers[helper_name](obj[idx], value)


def _restricted_import(
    name: str,
    globals_dict: dict[str, Any] | None = None,
    locals_dict: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise _SandboxAbort("Relative imports are not allowed in SDF scripts")
    proxy = _SAFE_MODULES.get(name)
    if proxy is None:
        raise _SandboxAbort(f"Runtime import of {name!r} is forbidden")
    if fromlist:
        exports = object.__getattribute__(proxy, "_exports")
        for item in fromlist:
            if item == "*" or item.startswith("_") or item not in exports:
                raise _SandboxAbort(
                    f"Import of {item!r} from {name!r} is not allowed"
                )
    return proxy


def _safe_range(*args: Any) -> range:
    r = builtins.range(*args)
    if len(r) > _MAX_RANGE_LENGTH:
        raise _SandboxAbort(
            f"range() length {len(r)} exceeds sandbox limit ({_MAX_RANGE_LENGTH})"
        )
    return r


def _safe_iter(*args: Any) -> Any:
    if len(args) != 1:
        raise _SandboxAbort(
            "2-argument iter(callable, sentinel) is not allowed in SDF sandbox"
        )
    return builtins.iter(args[0])


def _safe_sum(iterable: Any, start: Any = 0) -> Any:
    if isinstance(start, bool) or not isinstance(start, (int, float, complex)):
        raise _SandboxAbort(
            f"sum() start value must be numeric in SDF sandbox, got {type(start).__name__}"
        )
    total = start
    count = 0
    for item in iterable:
        count += 1
        if count > _MAX_COLLECTION_ITEMS:
            raise _SandboxAbort(
                f"sum() input length exceeds sandbox limit ({_MAX_COLLECTION_ITEMS})"
            )
        if not isinstance(item, (int, float, complex)):
            raise _SandboxAbort(
                f"sum() items must be numeric in SDF sandbox, got {type(item).__name__}"
            )
        total = _safe_add(total, item)
    return total


def _make_restricted_builtins() -> dict[str, Any]:
    safe: dict[str, Any] = {
        name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES
    }
    safe["range"] = _safe_range
    safe["iter"] = _safe_iter
    safe["pow"] = _safe_pow
    safe["sum"] = _safe_sum
    safe["repr"] = _safe_repr
    safe["str"] = _safe_str
    safe["print"] = _safe_print
    safe["__import__"] = _restricted_import
    return safe


# ---------------------------------------------------------------------------
# Safe Manifold3D 4.0.0 Proxy Namespace
# ---------------------------------------------------------------------------


def _clamp_quality(
    quality: Any = None,
    circular_segments: Any = None,
) -> int | None:
    val = quality if quality is not None else circular_segments
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _SandboxAbort(
            f"Circular quality must be an int or None, got {type(val).__name__}"
        )
    q = int(val)
    if q <= 0:
        return 0
    return max(3, min(q, _MAX_CIRCULAR_QUALITY))


def _clamp_divisions(n_divisions: Any) -> int:
    if isinstance(n_divisions, bool) or not isinstance(n_divisions, (int, float)):
        raise _SandboxAbort(
            f"n_divisions must be an int, got {type(n_divisions).__name__}"
        )
    return max(0, min(int(n_divisions), _MAX_EXTRUDE_DIVISIONS))


def _materialize_bounded(iterable: Any, *, limit: int, label: str) -> list[Any]:
    out: list[Any] = []
    for item in iterable:
        if len(out) >= limit:
            raise _SandboxAbort(f"{label} exceeds maximum item count ({limit})")
        out.append(item)
    return out


def _validate_2d_points_bounded(
    points: Any,
    *,
    limit: int,
    label: str,
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for pt in points:
        if len(out) >= limit:
            raise _SandboxAbort(f"{label} exceeds maximum point count ({limit})")
        coords = _materialize_bounded(pt, limit=3, label=label)
        if len(coords) != 2:
            raise ValueError(f"{label} point must have length 2, got {len(coords)}")
        out.append((float(coords[0]), float(coords[1])))
    return out


def _as_vec2(val: Any, *, label: str = "vector") -> tuple[float, float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        s = float(val)
        return (s, s)
    items = _materialize_bounded(val, limit=4, label=label)
    vals = tuple(float(v) for v in items)
    if len(vals) != 2:
        raise ValueError(f"{label} must have length 2, got {len(vals)}")
    return (vals[0], vals[1])


def _as_vec3(val: Any, *, label: str = "vector") -> tuple[float, float, float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        s = float(val)
        return (s, s, s)
    items = _materialize_bounded(val, limit=4, label=label)
    vals = tuple(float(v) for v in items)
    if len(vals) != 3:
        raise ValueError(f"{label} must have length 3, got {len(vals)}")
    return (vals[0], vals[1], vals[2])


def _validate_flat_points(points: Any, *, dim: int, label: str) -> list[tuple[float, ...]]:
    out: list[tuple[float, ...]] = []
    for pt in points:
        if len(out) >= _MAX_COLLECTION_ITEMS:
            raise _SandboxAbort(
                f"{label} exceeds maximum vertex count ({_MAX_COLLECTION_ITEMS})"
            )
        coords = tuple(
            float(v) for v in _materialize_bounded(pt, limit=dim + 1, label=label)
        )
        if len(coords) != dim:
            raise ValueError(f"{label} point must have length {dim}, got {len(coords)}")
        out.append(coords)
    return out


def _validate_contours_2d(contours: Any, *, label: str) -> Any:
    """Materialize 2D single-contour or multi-contour input under total vertex budget."""
    raw_items = _materialize_bounded(contours, limit=_MAX_COLLECTION_ITEMS, label=label)
    if not raw_items:
        return []
    first = raw_items[0]
    if isinstance(first, (list, tuple)) and len(first) == 2 and all(
        isinstance(c, (int, float)) and not isinstance(c, bool) for c in first
    ):
        return _validate_flat_points(raw_items, dim=2, label=label)

    total_verts = 0
    result: list[list[tuple[float, float]]] = []
    for contour in raw_items:
        pts: list[tuple[float, float]] = []
        for pt in contour:
            total_verts += 1
            if total_verts > _MAX_COLLECTION_ITEMS:
                raise _SandboxAbort(
                    f"{label} exceeds maximum total vertex count ({_MAX_COLLECTION_ITEMS})"
                )
            coords = tuple(
                float(v) for v in _materialize_bounded(pt, limit=3, label=label)
            )
            if len(coords) != 2:
                raise ValueError(
                    f"{label} vertex must have length 2, got {len(coords)}"
                )
            pts.append((coords[0], coords[1]))
        result.append(pts)
    return result


class _SafeEnumProxy(_ReadOnlyProxy):
    """Read-only proxy for whitelisted manifold3d enum namespaces."""

    __slots__ = ("_name", "_members")

    def __init__(self, name: str, members: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_members", dict(members))

    def __getattr__(self, name: str) -> Any:
        members = object.__getattribute__(self, "_members")
        if name in members:
            return members[name]
        proxy_name = object.__getattribute__(self, "_name")
        raise _SandboxAbort(
            f"Access to m3d.{proxy_name}.{name!r} is not allowed in SDF sandbox"
        )


class _SafeManifold(_ReadOnlyProxy):
    """Read-only proxy around manifold3d.Manifold exposing strictly the spec-approved surface."""

    __slots__ = ("_man",)

    def __init__(self, man: m3d.Manifold) -> None:
        object.__setattr__(self, "_man", man)

    def _raw(self) -> m3d.Manifold:
        return object.__getattribute__(self, "_man")

    def __add__(self, other: _SafeManifold) -> _SafeManifold:
        return _SafeManifold(self._raw() + _unwrap_manifold(other))

    def __sub__(self, other: _SafeManifold) -> _SafeManifold:
        return _SafeManifold(self._raw() - _unwrap_manifold(other))

    def __xor__(self, other: _SafeManifold) -> _SafeManifold:
        return _SafeManifold(self._raw() ^ _unwrap_manifold(other))

    def translate(self, v: Sequence[float]) -> _SafeManifold:
        return _SafeManifold(self._raw().translate(_as_vec3(v, label="translate")))

    def rotate(self, degrees: Sequence[float]) -> _SafeManifold:
        return _SafeManifold(self._raw().rotate(_as_vec3(degrees, label="rotate")))

    def scale(self, v: float | Sequence[float]) -> _SafeManifold:
        return _SafeManifold(self._raw().scale(_as_vec3(v, label="scale")))

    def mirror(self, normal: Sequence[float]) -> _SafeManifold:
        return _SafeManifold(self._raw().mirror(_as_vec3(normal, label="mirror")))

    def hull(self) -> _SafeManifold:
        return _SafeManifold(self._raw().hull())

    def smooth_by_normals(self) -> _SafeManifold:
        return _SafeManifold(self._raw().smooth_by_normals())

    def simplify(self, tolerance: float = 0.0) -> _SafeManifold:
        return _SafeManifold(self._raw().simplify(float(tolerance)))

    def trim_by_plane(
        self,
        normal: Sequence[float],
        origin_offset: float,
    ) -> _SafeManifold:
        return _SafeManifold(
            self._raw().trim_by_plane(
                _as_vec3(normal, label="normal"), float(origin_offset)
            )
        )

    def split_by_plane(
        self,
        normal: Sequence[float],
        origin_offset: float,
    ) -> tuple[_SafeManifold, _SafeManifold]:
        a, b = self._raw().split_by_plane(
            _as_vec3(normal, label="normal"), float(origin_offset)
        )
        return (_SafeManifold(a), _SafeManifold(b))

    def bounding_box(self) -> tuple[float, float, float, float, float, float]:
        bb = self._raw().bounding_box()
        return (
            float(bb[0]),
            float(bb[1]),
            float(bb[2]),
            float(bb[3]),
            float(bb[4]),
            float(bb[5]),
        )

    def volume(self) -> float:
        return float(self._raw().volume())

    def surface_area(self) -> float:
        return float(self._raw().surface_area())

    def num_tri(self) -> int:
        return int(self._raw().num_tri())

    def num_vert(self) -> int:
        return int(self._raw().num_vert())

    def is_empty(self) -> bool:
        return bool(self._raw().is_empty())

    def decompose(self) -> list[_SafeManifold]:
        return [_SafeManifold(part) for part in self._raw().decompose()]

    def __getattr__(self, name: str) -> Any:
        raise _SandboxAbort(
            f"Access to Manifold.{name!r} is not allowed in SDF sandbox"
        )


def _unwrap_manifold(obj: Any) -> m3d.Manifold:
    if isinstance(obj, _SafeManifold):
        return object.__getattribute__(obj, "_man")
    if isinstance(obj, m3d.Manifold):
        return obj
    raise OrganicMeshError(f"Expected Manifold, got {type(obj).__name__}")


class _SafeCrossSection(_ReadOnlyProxy):
    """Sandboxed wrapper around manifold3d.CrossSection clamping tessellation budgets."""

    __slots__ = ("_cs",)

    def __init__(self, cs: m3d.CrossSection) -> None:
        object.__setattr__(self, "_cs", cs)

    def _raw(self) -> m3d.CrossSection:
        return object.__getattribute__(self, "_cs")

    def __add__(self, other: _SafeCrossSection) -> _SafeCrossSection:
        return _SafeCrossSection(self._raw() + _unwrap_cross_section(other))

    def __sub__(self, other: _SafeCrossSection) -> _SafeCrossSection:
        return _SafeCrossSection(self._raw() - _unwrap_cross_section(other))

    def __xor__(self, other: _SafeCrossSection) -> _SafeCrossSection:
        return _SafeCrossSection(self._raw() ^ _unwrap_cross_section(other))

    def extrude(
        self,
        height: float,
        n_divisions: int = 0,
        twist_degrees: float = 0.0,
        scale_top: float | Sequence[float] = (1.0, 1.0),
    ) -> _SafeManifold:
        return _SafeManifold(
            self._raw().extrude(
                float(height),
                _clamp_divisions(n_divisions),
                float(twist_degrees),
                _as_vec2(scale_top, label="scale_top"),
            )
        )

    def revolve(
        self,
        quality: int | None = None,
        revolve_degrees: float = 360.0,
        *,
        circular_segments: int | None = None,
    ) -> _SafeManifold:
        return _SafeManifold(
            self._raw().revolve(
                _clamp_quality(quality, circular_segments),
                float(revolve_degrees),
            )
        )

    def offset(
        self,
        delta: float,
        join_type: m3d.JoinType = m3d.JoinType.Round,
        miter_limit: float = 2.0,
        quality: int | None = None,
        *,
        circular_segments: int | None = None,
    ) -> _SafeCrossSection:
        return _SafeCrossSection(
            self._raw().offset(
                float(delta),
                join_type,
                float(miter_limit),
                _clamp_quality(quality, circular_segments),
            )
        )

    def translate(self, v: Sequence[float]) -> _SafeCrossSection:
        return _SafeCrossSection(self._raw().translate(_as_vec2(v, label="translate")))

    def rotate(self, degrees: float) -> _SafeCrossSection:
        return _SafeCrossSection(self._raw().rotate(float(degrees)))

    def scale(self, v: float | Sequence[float]) -> _SafeCrossSection:
        return _SafeCrossSection(self._raw().scale(_as_vec2(v, label="scale")))

    def mirror(self, ax: Sequence[float]) -> _SafeCrossSection:
        return _SafeCrossSection(self._raw().mirror(_as_vec2(ax, label="mirror")))

    def hull(self) -> _SafeCrossSection:
        return _SafeCrossSection(self._raw().hull())

    def simplify(self, tolerance: float = 1e-6) -> _SafeCrossSection:
        return _SafeCrossSection(self._raw().simplify(float(tolerance)))

    def decompose(self) -> list[_SafeCrossSection]:
        return [_SafeCrossSection(part) for part in self._raw().decompose()]

    def area(self) -> float:
        return float(self._raw().area())

    def bounds(self) -> tuple[float, float, float, float]:
        b = self._raw().bounds()
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

    def is_empty(self) -> bool:
        return bool(self._raw().is_empty())

    def num_contour(self) -> int:
        return int(self._raw().num_contour())

    def num_vert(self) -> int:
        return int(self._raw().num_vert())

    def winding_number(self, pt: Sequence[float]) -> int:
        return int(self._raw().winding_number(_as_vec2(pt, label="pt")))

    def __getattr__(self, name: str) -> Any:
        raise _SandboxAbort(
            f"Access to CrossSection.{name!r} is not allowed in SDF sandbox"
        )


def _unwrap_cross_section(obj: Any) -> m3d.CrossSection:
    if isinstance(obj, _SafeCrossSection):
        return object.__getattribute__(obj, "_cs")
    if isinstance(obj, m3d.CrossSection):
        return obj
    raise OrganicMeshError(f"Expected CrossSection, got {type(obj).__name__}")


class _SafeCrossSectionFactory(_ReadOnlyProxy):
    """Whitelisted manifold3d.CrossSection factory proxy."""

    __slots__ = ()

    def square(
        self,
        size: float | Sequence[float],
        center: bool = False,
    ) -> _SafeCrossSection:
        return _SafeCrossSection(
            m3d.CrossSection.square(_as_vec2(size, label="size"), bool(center))
        )

    def circle(
        self,
        radius: float,
        quality: int | None = None,
        *,
        circular_segments: int | None = None,
    ) -> _SafeCrossSection:
        return _SafeCrossSection(
            m3d.CrossSection.circle(
                float(radius),
                _clamp_quality(quality, circular_segments),
            )
        )

    def regular_polygon(
        self,
        radius: float,
        n_sides: int = 6,
    ) -> _SafeCrossSection:
        sides = max(3, min(int(n_sides), _MAX_CIRCULAR_QUALITY))
        return _SafeCrossSection(m3d.CrossSection.circle(float(radius), sides))

    def polygon(self, contours: Any) -> _SafeCrossSection:
        clean = _validate_contours_2d(contours, label="CrossSection.polygon")
        return _SafeCrossSection(m3d.CrossSection(clean))

    def even_odd(self, contours: Any) -> _SafeCrossSection:
        clean = _validate_contours_2d(contours, label="CrossSection.even_odd")
        return _SafeCrossSection(m3d.CrossSection.even_odd(clean))

    def non_zero(self, contours: Any) -> _SafeCrossSection:
        clean = _validate_contours_2d(contours, label="CrossSection.non_zero")
        return _SafeCrossSection(m3d.CrossSection.non_zero(clean))

    def batch_boolean(
        self,
        cross_sections: Sequence[_SafeCrossSection],
        op: m3d.OpType,
    ) -> _SafeCrossSection:
        items = _materialize_bounded(
            cross_sections,
            limit=_MAX_BOOLEAN_BATCH,
            label="CrossSection.batch_boolean",
        )
        raw_items = [_unwrap_cross_section(cs) for cs in items]
        return _SafeCrossSection(m3d.CrossSection.batch_boolean(raw_items, op))

    def hull_points(self, points: Sequence[Sequence[float]]) -> _SafeCrossSection:
        clean = _validate_flat_points(points, dim=2, label="CrossSection.hull_points")
        return _SafeCrossSection(m3d.CrossSection.hull_points(clean))

    def __getattr__(self, name: str) -> Any:
        raise _SandboxAbort(
            f"Access to m3d.CrossSection.{name!r} is not allowed in SDF sandbox"
        )


class _SafeManifoldFactory(_ReadOnlyProxy):
    """Whitelisted manifold3d.Manifold factory proxy for manifold3d 4.0.0."""

    __slots__ = ()

    def cube(
        self,
        size: float | Sequence[float] = (1.0, 1.0, 1.0),
        center: bool = False,
    ) -> _SafeManifold:
        return _SafeManifold(
            m3d.Manifold.cube(_as_vec3(size, label="cube size"), bool(center))
        )

    def cylinder(
        self,
        height: float,
        radius_low: float,
        radius_high: float = -1.0,
        quality: int | None = None,
        center: bool = False,
        *,
        circular_segments: int | None = None,
    ) -> _SafeManifold:
        return _SafeManifold(
            m3d.Manifold.cylinder(
                float(height),
                float(radius_low),
                float(radius_high),
                _clamp_quality(quality, circular_segments),
                bool(center),
            )
        )

    def sphere(
        self,
        radius: float,
        quality: int | None = None,
        *,
        circular_segments: int | None = None,
    ) -> _SafeManifold:
        return _SafeManifold(
            m3d.Manifold.sphere(
                float(radius),
                _clamp_quality(quality, circular_segments),
            )
        )

    def tetrahedron(self) -> _SafeManifold:
        return _SafeManifold(m3d.Manifold.tetrahedron())

    def extrude(
        self,
        cross_section: _SafeCrossSection,
        height: float,
        n_divisions: int = 0,
        twist_degrees: float = 0.0,
        scale_top: float | Sequence[float] = (1.0, 1.0),
    ) -> _SafeManifold:
        cs = _unwrap_cross_section(cross_section)
        return _SafeManifold(
            m3d.Manifold.extrude(
                cs,
                float(height),
                _clamp_divisions(n_divisions),
                float(twist_degrees),
                _as_vec2(scale_top, label="scale_top"),
            )
        )

    def revolve(
        self,
        cross_section: _SafeCrossSection,
        quality: int | None = None,
        revolve_degrees: float = 360.0,
        *,
        circular_segments: int | None = None,
    ) -> _SafeManifold:
        cs = _unwrap_cross_section(cross_section)
        return _SafeManifold(
            m3d.Manifold.revolve(
                cs,
                _clamp_quality(quality, circular_segments),
                float(revolve_degrees),
            )
        )

    def batch_boolean(
        self,
        manifolds: Sequence[_SafeManifold],
        op: m3d.OpType,
    ) -> _SafeManifold:
        items = _materialize_bounded(
            manifolds,
            limit=_MAX_BOOLEAN_BATCH,
            label="Manifold.batch_boolean",
        )
        raw_items = [_unwrap_manifold(item) for item in items]
        return _SafeManifold(m3d.Manifold.batch_boolean(raw_items, op))

    def hull_points(self, points: Sequence[Sequence[float]]) -> _SafeManifold:
        clean = _validate_flat_points(points, dim=3, label="Manifold.hull_points")
        return _SafeManifold(m3d.Manifold.hull_points(clean))

    def __getattr__(self, name: str) -> Any:
        raise _SandboxAbort(
            f"Access to m3d.Manifold.{name!r} is not allowed in SDF sandbox"
        )


class _SafeManifoldNamespace(_ReadOnlyProxy):
    """Sandboxed ``m3d`` namespace injected into ``build(sdf, m3d, params, box)``."""

    __slots__ = ("Manifold", "CrossSection", "OpType", "JoinType")

    def __init__(self) -> None:
        object.__setattr__(self, "Manifold", _SafeManifoldFactory())
        object.__setattr__(self, "CrossSection", _SafeCrossSectionFactory())
        object.__setattr__(
            self,
            "OpType",
            _SafeEnumProxy(
                "OpType",
                {
                    "Add": m3d.OpType.Add,
                    "Intersect": m3d.OpType.Intersect,
                    "Subtract": m3d.OpType.Subtract,
                },
            ),
        )
        object.__setattr__(
            self,
            "JoinType",
            _SafeEnumProxy(
                "JoinType",
                {
                    "Bevel": m3d.JoinType.Bevel,
                    "Miter": m3d.JoinType.Miter,
                    "Round": m3d.JoinType.Round,
                    "Square": m3d.JoinType.Square,
                },
            ),
        )

    def __getattr__(self, name: str) -> Any:
        raise _SandboxAbort(
            f"Access to m3d.{name!r} is not allowed in SDF sandbox"
        )


# ---------------------------------------------------------------------------
# Safe Bounds3 & SDF3 Instance Proxies + Factory Namespace (never leak raw objects)
# ---------------------------------------------------------------------------


class _SafeBounds3(_ReadOnlyProxy):
    """Read-only proxy exposing plain scalar/tuple properties of a Bounds3."""

    __slots__ = ("_bounds",)

    def __init__(self, bounds: Bounds3) -> None:
        object.__setattr__(self, "_bounds", bounds)

    def _raw(self) -> Bounds3:
        return object.__getattribute__(self, "_bounds")

    @property
    def bmin(self) -> tuple[float, float, float]:
        b = self._raw().bmin
        return (float(b[0]), float(b[1]), float(b[2]))

    @property
    def bmax(self) -> tuple[float, float, float]:
        b = self._raw().bmax
        return (float(b[0]), float(b[1]), float(b[2]))

    @property
    def size(self) -> tuple[float, float, float]:
        s = self._raw().size
        return (float(s[0]), float(s[1]), float(s[2]))

    @property
    def center(self) -> tuple[float, float, float]:
        c = self._raw().center
        return (float(c[0]), float(c[1]), float(c[2]))

    @property
    def x_min(self) -> float:
        return float(self._raw().x_min)

    @property
    def x_max(self) -> float:
        return float(self._raw().x_max)

    @property
    def y_min(self) -> float:
        return float(self._raw().y_min)

    @property
    def y_max(self) -> float:
        return float(self._raw().y_max)

    @property
    def z_min(self) -> float:
        return float(self._raw().z_min)

    @property
    def z_max(self) -> float:
        return float(self._raw().z_max)

    @property
    def is_valid(self) -> bool:
        return bool(self._raw().is_valid)

    def __getattr__(self, name: str) -> Any:
        raise _SandboxAbort(
            f"Access to Bounds3.{name!r} is not allowed in SDF sandbox"
        )


class _SafeSDF3(_ReadOnlyProxy):
    """Read-only, non-callable proxy wrapping an SDF3 with cumulative DAG cost tracking."""

    __slots__ = ("_sdf", "_cost", "_deadline", "_tight_bounds_calls")

    def __init__(
        self,
        sdf_obj: SDF3,
        cost: int = 1,
        deadline: float | None = None,
        tight_bounds_calls: list[int] | None = None,
    ) -> None:
        if cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"SDF expression graph cost ({cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        object.__setattr__(self, "_sdf", sdf_obj)
        object.__setattr__(self, "_cost", int(cost))
        object.__setattr__(self, "_deadline", deadline)
        object.__setattr__(
            self,
            "_tight_bounds_calls",
            tight_bounds_calls if tight_bounds_calls is not None else [0],
        )

    def _raw(self) -> SDF3:
        return object.__getattribute__(self, "_sdf")

    def _node_cost(self) -> int:
        return int(object.__getattribute__(self, "_cost"))

    def _get_deadline(self) -> float | None:
        return object.__getattribute__(self, "_deadline")

    def _get_tight_bounds_calls(self) -> list[int]:
        return object.__getattribute__(self, "_tight_bounds_calls")

    def _wrap(self, sdf_obj: SDF3, cost: int) -> _SafeSDF3:
        return _SafeSDF3(
            sdf_obj,
            cost,
            deadline=self._get_deadline(),
            tight_bounds_calls=self._get_tight_bounds_calls(),
        )

    # --- Read-only Bounds Inspection ---

    @property
    def bounds(self) -> _SafeBounds3 | None:
        b = self._raw().bounds
        if b is None:
            return None
        return _SafeBounds3(b)

    @property
    def size(self) -> tuple[float, float, float]:
        s = self._raw().size
        return (float(s[0]), float(s[1]), float(s[2]))

    @property
    def center(self) -> tuple[float, float, float]:
        c = self._raw().center
        return (float(c[0]), float(c[1]), float(c[2]))

    @property
    def x_min(self) -> float:
        return float(self._raw().x_min)

    @property
    def x_max(self) -> float:
        return float(self._raw().x_max)

    @property
    def y_min(self) -> float:
        return float(self._raw().y_min)

    @property
    def y_max(self) -> float:
        return float(self._raw().y_max)

    @property
    def z_min(self) -> float:
        return float(self._raw().z_min)

    @property
    def z_max(self) -> float:
        return float(self._raw().z_max)

    def face_center(self, side: str) -> tuple[float, float, float]:
        fc = self._raw().face_center(side)
        return (float(fc[0]), float(fc[1]), float(fc[2]))

    # --- Declarative Spatial Layout ---

    def move(
        self,
        dx: float | Sequence[float],
        dy: float = 0.0,
        dz: float = 0.0,
    ) -> _SafeSDF3:
        if isinstance(dx, (int, float)) and not isinstance(dx, bool):
            delta: tuple[float, float, float] = (float(dx), float(dy), float(dz))
        else:
            delta = _as_vec3(dx, label="move")
        return self._wrap(self._raw().move(delta), self._node_cost() + 1)

    def at(
        self,
        x: float | Sequence[float],
        y: float = 0.0,
        z: float = 0.0,
    ) -> _SafeSDF3:
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            target: tuple[float, float, float] = (float(x), float(y), float(z))
        else:
            target = _as_vec3(x, label="at")
        return self._wrap(self._raw().at(target), self._node_cost() + 1)

    def rx(
        self, angle_deg: float, center: Sequence[float] = (0.0, 0.0, 0.0)
    ) -> _SafeSDF3:
        return self._wrap(
            self._raw().rx(float(angle_deg), center=_as_vec3(center, label="rx center")),
            self._node_cost() + 1,
        )

    def ry(
        self, angle_deg: float, center: Sequence[float] = (0.0, 0.0, 0.0)
    ) -> _SafeSDF3:
        return self._wrap(
            self._raw().ry(float(angle_deg), center=_as_vec3(center, label="ry center")),
            self._node_cost() + 1,
        )

    def rz(
        self, angle_deg: float, center: Sequence[float] = (0.0, 0.0, 0.0)
    ) -> _SafeSDF3:
        return self._wrap(
            self._raw().rz(float(angle_deg), center=_as_vec3(center, label="rz center")),
            self._node_cost() + 1,
        )

    def attach_to(
        self,
        target: _SafeSDF3,
        side: str = "+z",
        *,
        overlap: float = 0.0,
        align: str | None = "center",
    ) -> _SafeSDF3:
        target_raw = _unwrap_sdf3(target)
        return self._wrap(
            self._raw().attach_to(
                target_raw,
                side=side,
                overlap=float(overlap),
                align=align,
            ),
            self._node_cost() + 1,
        )

    def clip(
        self,
        *,
        x_min: float | None = None,
        x_max: float | None = None,
        y_min: float | None = None,
        y_max: float | None = None,
        z_min: float | None = None,
        z_max: float | None = None,
        k: float = 0.0,
    ) -> _SafeSDF3:
        return self._wrap(
            self._raw().clip(
                x_min=x_min,
                x_max=x_max,
                y_min=y_min,
                y_max=y_max,
                z_min=z_min,
                z_max=z_max,
                k=float(k),
            ),
            self._node_cost() + 2,
        )

    def flat_bottom(self, z: float = 0.0, *, k: float = 0.0) -> _SafeSDF3:
        return self._wrap(
            self._raw().flat_bottom(float(z), k=float(k)),
            self._node_cost() + 2,
        )

    def flat_top(self, z: float, *, k: float = 0.0) -> _SafeSDF3:
        return self._wrap(
            self._raw().flat_top(float(z), k=float(k)),
            self._node_cost() + 2,
        )

    def round_edges(self, radius: float) -> _SafeSDF3:
        return self._wrap(
            self._raw().round_edges(float(radius)),
            self._node_cost() + 2,
        )

    def hollow(
        self,
        wall: float,
        *,
        open_top: bool = True,
        open_bottom: bool = False,
        bottom_thickness: float | None = None,
        top_thickness: float | None = None,
        k: float = 0.0,
    ) -> _SafeSDF3:
        mult = 2 + (1 if open_top else 0) + (1 if open_bottom else 0)
        new_cost = self._node_cost() * mult + 4
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"SDF expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(
            self._raw().hollow(
                float(wall),
                open_top=bool(open_top),
                open_bottom=bool(open_bottom),
                bottom_thickness=None if bottom_thickness is None else float(bottom_thickness),
                top_thickness=None if top_thickness is None else float(top_thickness),
                k=float(k),
            ),
            new_cost,
        )

    def align(
        self,
        x: str | None = None,
        y: str | None = None,
        z: str | None = None,
        to: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> _SafeSDF3:
        return self._wrap(
            self._raw().align(x=x, y=y, z=z, to=_as_vec3(to, label="align to")),
            self._node_cost() + 1,
        )

    def center_xy(self, x: float = 0.0, y: float = 0.0) -> _SafeSDF3:
        return self._wrap(
            self._raw().center_xy(x=float(x), y=float(y)),
            self._node_cost() + 1,
        )

    def sit_on(
        self,
        target: _SafeSDF3 | float | int,
        *,
        overlap: float = 0.0,
    ) -> _SafeSDF3:
        if isinstance(target, (_SafeSDF3, SDF3)):
            target_arg: SDF3 | float = _unwrap_sdf3(target)
        elif isinstance(target, (int, float)) and not isinstance(target, bool):
            target_arg = float(target)
        else:
            raise OrganicMeshError(
                f"sit_on() target must be SDF3 or float, got {type(target).__name__}"
            )
        return self._wrap(
            self._raw().sit_on(target_arg, overlap=float(overlap)),
            self._node_cost() + 1,
        )

    def fit_box(
        self,
        box: _SafeBounds3 | Mapping[str, Any] | Sequence[Any] | None,
        *,
        margin: float = 0.0,
        keep_aspect: bool = True,
        anchor_z: str = "min",
    ) -> _SafeSDF3:
        if box is None:
            raise OrganicMeshError(
                "fit_box() received box=None; pass --box (or box={'min': ..., 'max': ...}) "
                "or an explicit (bmin, bmax) tuple"
            )
        bmin, bmax = _extract_box_bounds(box)
        return self._wrap(
            self._raw().fit_box(
                (bmin, bmax),
                margin=float(margin),
                keep_aspect=bool(keep_aspect),
                anchor_z=anchor_z,
            ),
            self._node_cost() + 2,
        )

    def tight_bounds(self, resolution: int = 24) -> _SafeBounds3:
        deadline = self._get_deadline()
        if deadline is not None and time.monotonic() > deadline:
            raise _SandboxAbort("SDF script exceeded wall-clock timeout")
        call_counter = self._get_tight_bounds_calls()
        call_counter[0] += 1
        if call_counter[0] > _MAX_TIGHT_BOUNDS_CALLS:
            raise _SandboxAbort(
                f"tight_bounds() call count exceeds sandbox limit ({_MAX_TIGHT_BOUNDS_CALLS})"
            )
        if isinstance(resolution, bool) or not isinstance(resolution, (int, float)):
            raise _SandboxAbort(
                f"tight_bounds resolution must be an int, got {type(resolution).__name__}"
            )
        clamped_res = max(4, min(int(resolution), _MAX_TIGHT_BOUNDS_RES))
        tb = self._raw().tight_bounds(resolution=clamped_res)
        if deadline is not None and time.monotonic() > deadline:
            raise _SandboxAbort("SDF script exceeded wall-clock timeout")
        return _SafeBounds3(tb)

    def __or__(self, other: _SafeSDF3) -> _SafeSDF3:
        other_raw, other_cost = _unwrap_sdf3_with_cost(other)
        new_cost = self._node_cost() + other_cost + 1
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"SDF expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(self._raw() | other_raw, new_cost)

    def __and__(self, other: _SafeSDF3) -> _SafeSDF3:
        other_raw, other_cost = _unwrap_sdf3_with_cost(other)
        new_cost = self._node_cost() + other_cost + 1
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"SDF expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(self._raw() & other_raw, new_cost)

    def __sub__(self, other: _SafeSDF3) -> _SafeSDF3:
        other_raw, other_cost = _unwrap_sdf3_with_cost(other)
        new_cost = self._node_cost() + other_cost + 1
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"SDF expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(self._raw() - other_raw, new_cost)

    def union(self, other: _SafeSDF3, k: float = 0.0) -> _SafeSDF3:
        other_raw, other_cost = _unwrap_sdf3_with_cost(other)
        new_cost = self._node_cost() + other_cost + 1
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"SDF expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(self._raw().union(other_raw, k=float(k)), new_cost)

    def intersect(self, other: _SafeSDF3, k: float = 0.0) -> _SafeSDF3:
        other_raw, other_cost = _unwrap_sdf3_with_cost(other)
        new_cost = self._node_cost() + other_cost + 1
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"SDF expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(self._raw().intersect(other_raw, k=float(k)), new_cost)

    def diff(self, other: _SafeSDF3, k: float = 0.0) -> _SafeSDF3:
        other_raw, other_cost = _unwrap_sdf3_with_cost(other)
        new_cost = self._node_cost() + other_cost + 1
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"SDF expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(self._raw().diff(other_raw, k=float(k)), new_cost)

    def translate(self, delta: Sequence[float]) -> _SafeSDF3:
        return self._wrap(self._raw().translate(delta), self._node_cost() + 1)

    def rotate(
        self,
        angle_deg: float,
        axis: str | Sequence[float] = "z",
        center: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> _SafeSDF3:
        return self._wrap(
            self._raw().rotate(angle_deg, axis=axis, center=center),
            self._node_cost() + 1,
        )

    def scale(
        self,
        factor: float | Sequence[float],
        center: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> _SafeSDF3:
        return self._wrap(
            self._raw().scale(factor, center=center),
            self._node_cost() + 1,
        )

    def mirror(self, axis: str | int = "x", center: float = 0.0) -> _SafeSDF3:
        return self._wrap(
            self._raw().mirror(axis=axis, center=center),
            self._node_cost() + 1,
        )

    def reflect(self, axis: str | int = "x", center: float = 0.0) -> _SafeSDF3:
        return self._wrap(
            self._raw().reflect(axis=axis, center=center),
            self._node_cost() + 1,
        )

    def shell(self, thickness: float) -> _SafeSDF3:
        return self._wrap(self._raw().shell(thickness), self._node_cost() + 1)

    def dilate(self, r: float) -> _SafeSDF3:
        return self._wrap(self._raw().dilate(r), self._node_cost() + 1)

    def erode(self, r: float) -> _SafeSDF3:
        return self._wrap(self._raw().erode(r), self._node_cost() + 1)

    def twist(self, deg_per_mm: float) -> _SafeSDF3:
        return self._wrap(self._raw().twist(deg_per_mm), self._node_cost() + 1)

    def bend(
        self, angle_deg: float, length: float, axis: str = "x"
    ) -> _SafeSDF3:
        return self._wrap(
            self._raw().bend(angle_deg, length, axis=axis),
            self._node_cost() + 1,
        )

    def taper_z(
        self,
        scale_bottom: float,
        scale_top: float,
        z0: float,
        z1: float,
    ) -> _SafeSDF3:
        return self._wrap(
            self._raw().taper_z(scale_bottom, scale_top, z0, z1),
            self._node_cost() + 1,
        )

    def repeat(
        self,
        spacing: float | Sequence[float],
        count: int | Sequence[int | None] | None = None,
    ) -> _SafeSDF3:
        return self._wrap(
            self._raw().repeat(spacing, count=count),
            self._node_cost() + 1,
        )

    def circular_array(
        self,
        count: int,
        center: Sequence[float] = (0.0, 0.0),
        *,
        start_angle: float = 0.0,
        mode: str = "auto",
        k: float = 0.0,
    ) -> _SafeSDF3:
        if isinstance(count, bool) or not isinstance(count, (int, float)):
            raise _SandboxAbort("circular_array count must be an int")
        n = int(count)
        if n < 1 or n > _MAX_UNION_SHAPES:
            raise _SandboxAbort(
                f"circular_array count ({n}) must be in 1..{_MAX_UNION_SHAPES}"
            )
        cx_cy = _as_vec2(center, label="circular_array center")
        raw = self._raw()
        mode_key = str(mode).strip().lower()
        kf = float(k)
        will_union = (
            mode_key == "union"
            or kf > 0.0
            or (mode_key == "auto" and _exceeds_polar_sector(raw.bounds, n, cx_cy[0], cx_cy[1]))
        )
        added_cost = (self._node_cost() * max(0, n - 1) + n) if will_union else 2
        new_cost = self._node_cost() + added_cost
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"circular_array expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(
            raw.circular_array(
                n,
                center=cx_cy,
                start_angle=float(start_angle),
                mode=mode,
                k=kf,
            ),
            new_cost,
        )

    def perforate(
        self,
        pattern: _SafeSDF3,
        *,
        x: tuple[float, float] | None = None,
        y: tuple[float, float] | None = None,
        z: tuple[float, float] | None = None,
        k: float = 2.0,
        overlap: float = 2.0,
    ) -> _SafeSDF3:
        pat_raw, pat_cost = _unwrap_sdf3_with_cost(pattern)
        new_cost = self._node_cost() + pat_cost + 4
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"perforate expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(
            self._raw().perforate(
                pat_raw,
                x=x,
                y=y,
                z=z,
                k=float(k),
                overlap=float(overlap),
            ),
            new_cost,
        )

    def noise(
        self,
        amplitude_mm: float = 2.0,
        freq_mm: float = 20.0,
        seed: int = 0,
    ) -> _SafeSDF3:
        return self._wrap(
            self._raw().noise(
                amplitude_mm=amplitude_mm, freq_mm=freq_mm, seed=seed
            ),
            self._node_cost() + 1,
        )

    def __getattr__(self, name: str) -> Any:
        raise _SandboxAbort(
            f"Access to SDF3.{name!r} is not allowed in SDF sandbox"
        )


def _unwrap_sdf3_with_cost(obj: Any) -> tuple[SDF3, int]:
    if isinstance(obj, _SafeSDF3):
        return (
            object.__getattribute__(obj, "_sdf"),
            int(object.__getattribute__(obj, "_cost")),
        )
    if isinstance(obj, SDF3):
        return (obj, 1)
    raise OrganicMeshError(f"Expected SDF3, got {type(obj).__name__}")


def _unwrap_sdf3(obj: Any) -> SDF3:
    return _unwrap_sdf3_with_cost(obj)[0]


def _extract_box_bounds(
    box_spec: _SafeBounds3 | Bounds3 | Mapping[str, Any] | Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if isinstance(box_spec, _SafeBounds3):
        raw_b = box_spec._raw()
        raw_min, raw_max = raw_b.bmin, raw_b.bmax
    elif isinstance(box_spec, Bounds3):
        raw_min, raw_max = box_spec.bmin, box_spec.bmax
    elif isinstance(box_spec, Mapping):
        if "min" not in box_spec or "max" not in box_spec:
            raise OrganicMeshError("box mapping must contain 'min' and 'max' keys")
        raw_min = box_spec["min"]
        raw_max = box_spec["max"]
    elif isinstance(box_spec, (list, tuple)) and len(box_spec) == 2:
        raw_min, raw_max = box_spec[0], box_spec[1]
    else:
        raise OrganicMeshError(
            "box must be a mapping with 'min'/'max' keys or a (box_min, box_max) pair"
        )
    try:
        bmin = tuple(float(v) for v in _materialize_bounded(raw_min, limit=4, label="box min"))
        bmax = tuple(float(v) for v in _materialize_bounded(raw_max, limit=4, label="box max"))
    except (TypeError, ValueError) as exc:
        raise OrganicMeshError(f"Invalid box bounds: {exc}") from exc
    if len(bmin) != 3 or len(bmax) != 3:
        raise OrganicMeshError("box 'min' and 'max' must be 3-element sequences")
    if not all(math.isfinite(v) for v in (*bmin, *bmax)):
        raise OrganicMeshError("box bounds must be finite numbers")
    if not all(hi > lo for lo, hi in zip(bmin, bmax)):
        raise OrganicMeshError(
            f"box 'max' must be strictly greater than 'min' on all axes, got min={bmin}, max={bmax}"
        )
    return (bmin[0], bmin[1], bmin[2]), (bmax[0], bmax[1], bmax[2])


_MAX_TRANSFORM_OPS = 64
_MAX_LOCATION_ITEMS = 256


class _SafeTransform(_ReadOnlyProxy):
    """Read-only proxy for build123d-style Pos/Rot transforms inside the SDF sandbox."""

    __slots__ = ("_tf",)

    def __init__(self, tf: Transform) -> None:
        if len(tf._ops) > _MAX_TRANSFORM_OPS:
            raise _SandboxAbort(
                f"Transform chain length ({len(tf._ops)}) exceeds sandbox limit ({_MAX_TRANSFORM_OPS})"
            )
        object.__setattr__(self, "_tf", tf)

    def _raw(self) -> Transform:
        return object.__getattribute__(self, "_tf")

    def __mul__(self, other: Any) -> Any:
        tf = self._raw()
        if isinstance(other, _SafeTransform):
            other_tf = other._raw()
            return _SafeTransform(Transform(tf._ops + other_tf._ops))
        if isinstance(other, _SafeLocationSet):
            other_loc = other._raw()
            return _SafeLocationSet(
                LocationSet([Transform(tf._ops + t._ops) for t in other_loc.transforms])
            )
        if isinstance(other, _SafeSDF3):
            raw_sdf, cost = _unwrap_sdf3_with_cost(other)
            new_cost = cost + max(1, len(tf._ops))
            if new_cost > _MAX_SDF_NODES:
                raise _SandboxAbort(
                    f"SDF expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
                )
            return other._wrap(tf.apply(raw_sdf), new_cost)
        if isinstance(other, _SafeManifold):
            return _SafeManifold(tf.apply(other._raw()))
        raise OrganicMeshError(
            f"Transform multiplication expects Transform, LocationSet, SDF3, or Manifold, got {type(other).__name__}"
        )

    def __getattr__(self, name: str) -> Any:
        raise _SandboxAbort(
            f"Access to Transform.{name!r} is not allowed in SDF sandbox"
        )


class _SafeLocationSet(_ReadOnlyProxy):
    """Read-only proxy for PolarLocations / GridLocations / Locations inside the SDF sandbox."""

    __slots__ = ("_loc",)

    def __init__(self, loc: LocationSet) -> None:
        if len(loc) > _MAX_LOCATION_ITEMS:
            raise _SandboxAbort(
                f"LocationSet size ({len(loc)}) exceeds sandbox limit ({_MAX_LOCATION_ITEMS})"
            )
        for tf in loc.transforms:
            if len(tf._ops) > _MAX_TRANSFORM_OPS:
                raise _SandboxAbort(
                    f"Transform chain length ({len(tf._ops)}) exceeds sandbox limit ({_MAX_TRANSFORM_OPS})"
                )
        object.__setattr__(self, "_loc", loc)

    def _raw(self) -> LocationSet:
        return object.__getattribute__(self, "_loc")

    def __len__(self) -> int:
        return len(self._raw())

    def __mul__(self, other: Any) -> Any:
        loc = self._raw()
        if isinstance(other, _SafeTransform):
            other_tf = other._raw()
            return _SafeLocationSet(
                LocationSet([Transform(t._ops + other_tf._ops) for t in loc.transforms])
            )
        if isinstance(other, _SafeLocationSet):
            other_loc = other._raw()
            total = len(loc) * len(other_loc)
            if total > _MAX_LOCATION_ITEMS:
                raise _SandboxAbort(
                    f"Composed LocationSet size ({total}) exceeds sandbox limit ({_MAX_LOCATION_ITEMS})"
                )
            return _SafeLocationSet(
                LocationSet(
                    [Transform(t1._ops + t2._ops) for t1 in loc.transforms for t2 in other_loc.transforms]
                )
            )
        if isinstance(other, _SafeSDF3):
            raw_sdf, cost = _unwrap_sdf3_with_cost(other)
            n = len(loc)
            new_cost = cost * n + n
            if new_cost > _MAX_SDF_NODES:
                raise _SandboxAbort(
                    f"LocationSet SDF graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
                )
            return other._wrap(loc.apply(raw_sdf), new_cost)
        if isinstance(other, _SafeManifold):
            return _SafeManifold(loc.apply(other._raw()))
        raise OrganicMeshError(
            f"LocationSet multiplication expects Transform, LocationSet, SDF3, or Manifold, got {type(other).__name__}"
        )

    def __getattr__(self, name: str) -> Any:
        raise _SandboxAbort(
            f"Access to LocationSet.{name!r} is not allowed in SDF sandbox"
        )


class _SafePartLocContext(_ReadOnlyProxy):
    """Read-only context manager pushing/popping placement transforms on _SafePartBuilder."""

    __slots__ = ("_builder", "_tfs")

    def __init__(self, builder: _SafePartBuilder, tfs: Sequence[Transform]) -> None:
        object.__setattr__(self, "_builder", builder)
        object.__setattr__(self, "_tfs", tuple(tfs))

    def __enter__(self) -> _SafePartBuilder:
        builder = object.__getattribute__(self, "_builder")
        tfs = object.__getattribute__(self, "_tfs")
        stack_list = object.__getattribute__(builder, "_loc_stack")
        # Guard Cartesian product size before pushing
        cur_count = 1
        for layer in stack_list:
            cur_count *= len(layer)
        if cur_count * len(tfs) > _MAX_LOCATION_ITEMS:
            raise _SandboxAbort(
                f"Nested Part location count ({cur_count * len(tfs)}) exceeds sandbox limit ({_MAX_LOCATION_ITEMS})"
            )
        stack_list.append(tfs)
        return builder

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        builder = object.__getattribute__(self, "_builder")
        stack_list = object.__getattribute__(builder, "_loc_stack")
        if stack_list:
            stack_list.pop()
        return False

    def __getattr__(self, name: str) -> Any:
        raise _SandboxAbort(
            f"Access to PartContext.{name!r} is not allowed in SDF sandbox"
        )


class _SafePartBuilder(_ReadOnlyProxy):
    """Read-only context manager proxy for ``with sdf.Part(k=...) as p:``."""

    __slots__ = ("_default_k", "_current", "_mesh_current", "_exact_ops", "_loc_stack", "_sdf_ns")

    def __init__(self, k: float = 0.0, *, sdf_ns: _SafeSdfNamespace | None = None) -> None:
        kf = float(k)
        if not math.isfinite(kf) or kf < 0.0:
            raise ValueError(f"Part default k must be finite and >= 0, got {k!r}")
        object.__setattr__(self, "_default_k", kf)
        object.__setattr__(self, "_current", None)
        object.__setattr__(self, "_mesh_current", None)
        object.__setattr__(self, "_exact_ops", [])
        object.__setattr__(self, "_loc_stack", [])
        object.__setattr__(self, "_sdf_ns", sdf_ns)

    def __enter__(self) -> _SafePartBuilder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def _active_transforms(self) -> list[Transform]:
        stack_list = object.__getattribute__(self, "_loc_stack")
        if not stack_list:
            return []
        acc: list[Transform] = [Transform(())]
        for layer in stack_list:
            acc = [Transform(a._ops + b._ops) for a in acc for b in layer]
        return acc

    def _place_sdf(self, shape: _SafeSDF3, *, k: float = 0.0) -> _SafeSDF3:
        tfs = self._active_transforms()
        if not tfs:
            return shape
        raw_sdf, cost = _unwrap_sdf3_with_cost(shape)
        n = len(tfs)
        new_cost = cost * n + n
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"Part placed SDF graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        if n == 1:
            return shape._wrap(tfs[0].apply(raw_sdf), new_cost)
        return shape._wrap(LocationSet(tfs).apply(raw_sdf, k=k), new_cost)

    def _place_manifold(self, man: _SafeManifold) -> m3d.Manifold:
        raw_man = man._raw()
        tfs = self._active_transforms()
        if not tfs:
            return raw_man
        if len(tfs) == 1:
            return tfs[0].apply(raw_man)
        return LocationSet(tfs).apply(raw_man)

    def locations(self, loc: _SafeTransform | _SafeLocationSet) -> _SafePartLocContext:
        if isinstance(loc, _SafeTransform):
            return _SafePartLocContext(self, (loc._raw(),))
        if isinstance(loc, _SafeLocationSet):
            return _SafePartLocContext(self, loc._raw().transforms)
        raise OrganicMeshError(
            f"Part.locations expects Transform or LocationSet, got {type(loc).__name__}"
        )

    def at(
        self,
        x: float | Sequence[float],
        y: float = 0.0,
        z: float = 0.0,
    ) -> _SafePartLocContext:
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            tf = Pos(float(x), float(y), float(z))
        else:
            tf = Pos(_as_vec3(x, label="Part.at"))
        return _SafePartLocContext(self, (tf,))

    def on_face(
        self,
        target: _SafeSDF3 | _SafeManifold,
        side: str = "top",
        *,
        offset: float = 0.0,
    ) -> _SafePartLocContext:
        if isinstance(target, _SafeSDF3):
            raw_target: Any = target._raw()
        elif isinstance(target, _SafeManifold):
            raw_target = target._raw()
        else:
            raise OrganicMeshError(
                f"Part.on_face expects SDF3 or Manifold, got {type(target).__name__}"
            )
        pt = _shape_face_center(raw_target, side, offset=float(offset))
        return _SafePartLocContext(self, (Pos(pt),))

    def polar(
        self,
        radius: float,
        count: int,
        start_angle: float = 0.0,
        *,
        angle: float = 360.0,
        rotate: bool = True,
    ) -> _SafePartLocContext:
        if isinstance(count, bool) or not isinstance(count, (int, float)):
            raise _SandboxAbort("Part.polar count must be an int")
        n = int(count)
        if n < 1 or n > _MAX_LOCATION_ITEMS:
            raise _SandboxAbort(
                f"Part.polar count ({n}) must be in 1..{_MAX_LOCATION_ITEMS}"
            )
        loc = PolarLocations(
            float(radius), n, float(start_angle), angle=float(angle), rotate=bool(rotate)
        )
        return _SafePartLocContext(self, loc.transforms)

    def grid(
        self,
        x_spacing: float,
        y_spacing: float,
        x_count: int,
        y_count: int,
        *,
        z: float = 0.0,
    ) -> _SafePartLocContext:
        nx, ny = int(x_count), int(y_count)
        if nx < 1 or ny < 1 or nx * ny > _MAX_LOCATION_ITEMS:
            raise _SandboxAbort(
                f"Part.grid size ({nx}x{ny}) must be in 1..{_MAX_LOCATION_ITEMS}"
            )
        loc = GridLocations(float(x_spacing), float(y_spacing), nx, ny, z=float(z))
        return _SafePartLocContext(self, loc.transforms)

    def add(self, shape: _SafeSDF3 | _SafeManifold, *, k: float | None = None) -> _SafePartBuilder:
        if isinstance(shape, _SafeManifold):
            exact_ops = object.__getattribute__(self, "_exact_ops")
            if len(exact_ops) >= _MAX_BOOLEAN_BATCH:
                raise _SandboxAbort(
                    f"Part exact boolean count exceeds sandbox limit ({_MAX_BOOLEAN_BATCH})"
                )
            exact_ops.append(("add", self._place_manifold(shape)))
            return self
        if not isinstance(shape, _SafeSDF3):
            raise OrganicMeshError(f"Part.add expects SDF3 or Manifold, got {type(shape).__name__}")
        cur = object.__getattribute__(self, "_current")
        eff_k = object.__getattribute__(self, "_default_k") if k is None else float(k)
        placed = self._place_sdf(shape, k=eff_k)
        nxt = placed if cur is None else cur.union(placed, k=eff_k)
        object.__setattr__(self, "_current", nxt)
        object.__setattr__(self, "_mesh_current", nxt)
        exact_ops = object.__getattribute__(self, "_exact_ops")
        exact_ops[:] = [op for op in exact_ops if op[0] != "trim_plane"]
        return self

    def sub(self, shape: _SafeSDF3 | _SafeManifold, *, k: float | None = None) -> _SafePartBuilder:
        if isinstance(shape, _SafeManifold):
            exact_ops = object.__getattribute__(self, "_exact_ops")
            if len(exact_ops) >= _MAX_BOOLEAN_BATCH:
                raise _SandboxAbort(
                    f"Part exact boolean count exceeds sandbox limit ({_MAX_BOOLEAN_BATCH})"
                )
            exact_ops.append(("sub", self._place_manifold(shape)))
            return self
        if not isinstance(shape, _SafeSDF3):
            raise OrganicMeshError(f"Part.sub expects SDF3 or Manifold, got {type(shape).__name__}")
        cur = object.__getattribute__(self, "_current")
        if cur is None:
            raise OrganicMeshError("Cannot subtract from an empty Part; call add() first.")
        eff_k = object.__getattribute__(self, "_default_k") if k is None else float(k)
        placed = self._place_sdf(shape, k=eff_k)
        nxt = cur.diff(placed, k=eff_k)
        object.__setattr__(self, "_current", nxt)
        object.__setattr__(self, "_mesh_current", nxt)
        exact_ops = object.__getattribute__(self, "_exact_ops")
        exact_ops[:] = [op for op in exact_ops if op[0] != "trim_plane"]
        return self

    cut = sub

    def intersect(self, shape: _SafeSDF3 | _SafeManifold, *, k: float | None = None) -> _SafePartBuilder:
        if isinstance(shape, _SafeManifold):
            exact_ops = object.__getattribute__(self, "_exact_ops")
            if len(exact_ops) >= _MAX_BOOLEAN_BATCH:
                raise _SandboxAbort(
                    f"Part exact boolean count exceeds sandbox limit ({_MAX_BOOLEAN_BATCH})"
                )
            exact_ops.append(("intersect", self._place_manifold(shape)))
            return self
        if not isinstance(shape, _SafeSDF3):
            raise OrganicMeshError(f"Part.intersect expects SDF3 or Manifold, got {type(shape).__name__}")
        cur = object.__getattribute__(self, "_current")
        if cur is None:
            raise OrganicMeshError("Cannot intersect an empty Part; call add() first.")
        eff_k = object.__getattribute__(self, "_default_k") if k is None else float(k)
        placed = self._place_sdf(shape, k=eff_k)
        nxt = cur.intersect(placed, k=eff_k)
        object.__setattr__(self, "_current", nxt)
        object.__setattr__(self, "_mesh_current", nxt)
        exact_ops = object.__getattribute__(self, "_exact_ops")
        exact_ops[:] = [op for op in exact_ops if op[0] != "trim_plane"]
        return self

    keep = intersect

    def clip(
        self,
        *,
        x_min: float | None = None,
        x_max: float | None = None,
        y_min: float | None = None,
        y_max: float | None = None,
        z_min: float | None = None,
        z_max: float | None = None,
        k: float = 0.0,
    ) -> _SafePartBuilder:
        cur = object.__getattribute__(self, "_current")
        if cur is None:
            raise OrganicMeshError("Cannot clip an empty Part; call add() first.")
        kf = float(k)
        clipped = cur.clip(
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            z_min=z_min,
            z_max=z_max,
            k=kf,
        )
        object.__setattr__(self, "_current", clipped)
        if kf <= 1e-12:
            pad = 6.0
            mesh_base = object.__getattribute__(self, "_mesh_current")
            if mesh_base is None:
                mesh_base = cur
            sdf_ns = object.__getattribute__(self, "_sdf_ns")
            loose_slab = sdf_ns.slab(
                x0=None if x_min is None else float(x_min) - pad,
                x1=None if x_max is None else float(x_max) + pad,
                y0=None if y_min is None else float(y_min) - pad,
                y1=None if y_max is None else float(y_max) + pad,
                z0=None if z_min is None else float(z_min) - pad,
                z1=None if z_max is None else float(z_max) + pad,
            )
            loose = mesh_base.intersect(loose_slab, k=0.0)
            object.__setattr__(self, "_mesh_current", loose)
            exact_ops = object.__getattribute__(self, "_exact_ops")
            if x_min is not None:
                exact_ops.append(("trim_plane", ((1.0, 0.0, 0.0), float(x_min))))
            if x_max is not None:
                exact_ops.append(("trim_plane", ((-1.0, 0.0, 0.0), -float(x_max))))
            if y_min is not None:
                exact_ops.append(("trim_plane", ((0.0, 1.0, 0.0), float(y_min))))
            if y_max is not None:
                exact_ops.append(("trim_plane", ((0.0, -1.0, 0.0), -float(y_max))))
            if z_min is not None:
                exact_ops.append(("trim_plane", ((0.0, 0.0, 1.0), float(z_min))))
            if z_max is not None:
                exact_ops.append(("trim_plane", ((0.0, 0.0, -1.0), -float(z_max))))
        else:
            object.__setattr__(self, "_mesh_current", clipped)
        return self

    def flat_bottom(self, z: float = 0.0, *, k: float = 0.0) -> _SafePartBuilder:
        return self.clip(z_min=float(z), k=float(k))

    def flat_top(self, z: float, *, k: float = 0.0) -> _SafePartBuilder:
        return self.clip(z_max=float(z), k=float(k))

    __add__ = add
    __iadd__ = add
    __or__ = add
    __ior__ = add
    __sub__ = sub
    __isub__ = sub
    __and__ = intersect
    __iand__ = intersect

    @property
    def result(self) -> _SafeSDF3:
        cur = object.__getattribute__(self, "_current")
        if cur is None:
            raise OrganicMeshError("Part is empty; add at least one SDF3 shape before reading .result")
        return cur

    @property
    def part(self) -> _SafeSDF3:
        return self.result

    @property
    def shape(self) -> _SafeSDF3:
        return self.result

    def to_manifold(
        self,
        box: _SafeBounds3 | Mapping[str, Any] | Sequence[Sequence[float]] | None = None,
        *,
        resolution: int | None = None,
        clip_to_box: bool | None = None,
        simplify_tol_mm: float | None = None,
        max_tris: int | None = None,
        narrow_band: bool | None = None,
        project_steps: int | None = None,
        keep_largest_component: bool = False,
    ) -> _SafeManifold:
        sdf_ns = object.__getattribute__(self, "_sdf_ns")
        if sdf_ns is None:
            raise OrganicMeshError("Part.to_manifold requires an active sandbox namespace")
        cur = object.__getattribute__(self, "_mesh_current")
        if cur is None:
            cur = object.__getattribute__(self, "_current")
        exact_ops = object.__getattribute__(self, "_exact_ops")
        man_proxy: _SafeManifold | None = None
        if cur is not None:
            man_proxy = sdf_ns.to_manifold(
                cur,
                box=box,
                resolution=resolution,
                clip_to_box=clip_to_box,
                simplify_tol_mm=simplify_tol_mm,
                max_tris=max_tris,
                narrow_band=narrow_band,
                project_steps=project_steps,
                keep_largest_component=keep_largest_component,
            )
        raw_man: m3d.Manifold | None = None if man_proxy is None else man_proxy._raw()
        for op, operand in exact_ops:
            if op == "add":
                raw_man = operand if raw_man is None else (raw_man + operand)
            elif op == "sub":
                if raw_man is None:
                    raise OrganicMeshError("Cannot apply exact subtraction to an empty Part")
                raw_man = raw_man - operand
            elif op == "intersect":
                if raw_man is None:
                    raise OrganicMeshError("Cannot apply exact intersection to an empty Part")
                raw_man = raw_man ^ operand
            elif op == "trim_plane":
                if raw_man is None:
                    raise OrganicMeshError("Cannot apply trim_plane to an empty Part")
                normal, offset = operand
                raw_man = raw_man.trim_by_plane(normal, offset)
        if raw_man is None:
            raise OrganicMeshError("Part is empty; add at least one SDF3 or Manifold before meshing")
        return _SafeManifold(raw_man)

    def __getattr__(self, name: str) -> Any:
        raise _SandboxAbort(
            f"Access to Part.{name!r} is not allowed in SDF sandbox"
        )


def _align_manifold(
    man: m3d.Manifold,
    align: Any,
    target: tuple[float, float, float],
) -> m3d.Manifold:
    norm = _normalize_align(align)
    if norm is None:
        return man
    bb = man.bounding_box()
    bmin = (float(bb[0]), float(bb[1]), float(bb[2]))
    bmax = (float(bb[3]), float(bb[4]), float(bb[5]))
    delta = [0.0, 0.0, 0.0]
    for i, mode in enumerate(norm):
        if mode is None:
            continue
        if mode == "min":
            delta[i] = target[i] - bmin[i]
        elif mode == "center":
            delta[i] = target[i] - 0.5 * (bmin[i] + bmax[i])
        elif mode == "max":
            delta[i] = target[i] - bmax[i]
        else:
            raise ValueError(f"align mode must be 'min', 'center', or 'max', got {mode!r}")
    if delta[0] == 0.0 and delta[1] == 0.0 and delta[2] == 0.0:
        return man
    return man.translate((delta[0], delta[1], delta[2]))


class _SafeSdfNamespace(_ReadOnlyProxy):
    """Curated ``sdf`` factory namespace injected into ``build(sdf, m3d, params, box)``."""

    __slots__ = (
        "Align",
        "_default_box",
        "_default_resolution",
        "_default_clip_to_box",
        "_default_simplify_tol_mm",
        "_default_max_tris",
        "_default_narrow_band",
        "_default_project_steps",
        "_deadline",
        "_to_manifold_calls",
        "_tight_bounds_calls",
    )

    def __init__(
        self,
        *,
        default_box: Mapping[str, Any] | None,
        default_resolution: int,
        default_clip_to_box: bool,
        default_simplify_tol_mm: float,
        default_max_tris: int,
        default_narrow_band: bool = True,
        default_project_steps: int = 2,
        deadline: float,
    ) -> None:
        object.__setattr__(
            self,
            "Align",
            _SafeEnumProxy(
                "Align",
                {"MIN": Align.MIN, "CENTER": Align.CENTER, "MAX": Align.MAX},
            ),
        )
        object.__setattr__(self, "_default_box", default_box)
        object.__setattr__(
            self,
            "_default_resolution",
            max(_MIN_RESOLUTION, min(int(default_resolution), _MAX_RESOLUTION)),
        )
        object.__setattr__(self, "_default_clip_to_box", bool(default_clip_to_box))
        object.__setattr__(
            self, "_default_simplify_tol_mm", max(0.0, float(default_simplify_tol_mm))
        )
        object.__setattr__(self, "_default_max_tris", max(0, int(default_max_tris)))
        object.__setattr__(self, "_default_narrow_band", bool(default_narrow_band))
        object.__setattr__(
            self, "_default_project_steps", max(0, min(int(default_project_steps), 8))
        )
        object.__setattr__(self, "_deadline", float(deadline))
        object.__setattr__(self, "_to_manifold_calls", [0])
        object.__setattr__(self, "_tight_bounds_calls", [0])

    def _wrap(self, sdf_obj: SDF3, cost: int = 1) -> _SafeSDF3:
        return _SafeSDF3(
            sdf_obj,
            cost,
            deadline=object.__getattribute__(self, "_deadline"),
            tight_bounds_calls=object.__getattribute__(self, "_tight_bounds_calls"),
        )

    def Pos(
        self,
        x: float | Sequence[float] = 0.0,
        y: float = 0.0,
        z: float = 0.0,
    ) -> _SafeTransform:
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            return _SafeTransform(Pos(float(x), float(y), float(z)))
        return _SafeTransform(Pos(_as_vec3(x, label="Pos")))

    def Rot(
        self,
        rx: float | Sequence[float] = 0.0,
        ry: float = 0.0,
        rz: float = 0.0,
    ) -> _SafeTransform:
        if isinstance(rx, (int, float)) and not isinstance(rx, bool):
            return _SafeTransform(Rot(float(rx), float(ry), float(rz)))
        return _SafeTransform(Rot(_as_vec3(rx, label="Rot")))

    def Part(self, k: float = 0.0) -> _SafePartBuilder:
        return _SafePartBuilder(k=float(k), sdf_ns=self)

    def Locations(self, *items: Any) -> _SafeLocationSet:
        if len(items) > _MAX_LOCATION_ITEMS:
            raise _SandboxAbort(
                f"sdf.Locations size ({len(items)}) exceeds sandbox limit ({_MAX_LOCATION_ITEMS})"
            )
        raw_items: list[Any] = []
        for it in items:
            if isinstance(it, _SafeTransform):
                raw_items.append(it._raw())
            elif isinstance(it, _SafeLocationSet):
                raw_items.append(it._raw())
            else:
                seq = _materialize_bounded(it, limit=4, label="sdf.Locations item")
                raw_items.append(tuple(float(v) for v in seq))
        return _SafeLocationSet(Locations(*raw_items))

    def PolarLocations(
        self,
        radius: float,
        count: int,
        start_angle: float = 0.0,
        *,
        angle: float = 360.0,
        rotate: bool = True,
        center: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> _SafeLocationSet:
        if isinstance(count, bool) or not isinstance(count, (int, float)):
            raise _SandboxAbort("sdf.PolarLocations count must be an int")
        n = int(count)
        if n < 1 or n > _MAX_LOCATION_ITEMS:
            raise _SandboxAbort(
                f"sdf.PolarLocations count ({n}) must be in 1..{_MAX_LOCATION_ITEMS}"
            )
        return _SafeLocationSet(
            PolarLocations(
                float(radius),
                n,
                float(start_angle),
                angle=float(angle),
                rotate=bool(rotate),
                center=_as_vec3(center, label="PolarLocations center"),
            )
        )

    def GridLocations(
        self,
        x_spacing: float,
        y_spacing: float,
        x_count: int,
        y_count: int,
        *,
        z: float = 0.0,
        center: Sequence[float] = (0.0, 0.0),
        align: tuple[str, str] = (Align.CENTER, Align.CENTER),
    ) -> _SafeLocationSet:
        nx, ny = int(x_count), int(y_count)
        if nx < 1 or ny < 1 or nx * ny > _MAX_LOCATION_ITEMS:
            raise _SandboxAbort(
                f"sdf.GridLocations size ({nx}x{ny}) must be in 1..{_MAX_LOCATION_ITEMS}"
            )
        return _SafeLocationSet(
            GridLocations(
                float(x_spacing),
                float(y_spacing),
                nx,
                ny,
                z=float(z),
                center=_as_vec2(center, label="GridLocations center"),
                align=align,
            )
        )

    def sphere(
        self,
        radius: float,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        align: Any = None,
    ) -> _SafeSDF3:
        return self._wrap(sphere(radius, center=center, align=align), 1)

    def ellipsoid(
        self,
        radii: Sequence[float],
        center: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        align: Any = None,
    ) -> _SafeSDF3:
        return self._wrap(ellipsoid(radii, center=center, align=align), 1)

    def box(
        self,
        size: float | Sequence[float],
        y_or_center: float | Sequence[float] | None = None,
        z: float | None = None,
        *,
        center: Sequence[float] | None = None,
        align: Any = None,
    ) -> _SafeSDF3:
        return self._wrap(
            box(size, y_or_center, z, center=center, align=align), 1
        )

    def rounded_box(
        self,
        size: float | Sequence[float],
        radius: float,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        align: Any = None,
    ) -> _SafeSDF3:
        return self._wrap(
            rounded_box(size, radius, center=center, align=align), 1
        )

    def cylinder(
        self,
        radius: float,
        height: float,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        align: Any = None,
    ) -> _SafeSDF3:
        return self._wrap(
            cylinder(radius, height, center=center, align=align), 1
        )

    def capped_cone(
        self,
        radius_bottom: float,
        radius_top: float,
        height: float,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        align: Any = None,
    ) -> _SafeSDF3:
        return self._wrap(
            capped_cone(
                radius_bottom, radius_top, height, center=center, align=align
            ),
            1,
        )

    def capsule(
        self, a: Sequence[float], b: Sequence[float], radius: float
    ) -> _SafeSDF3:
        return self._wrap(capsule(a, b, radius), 1)

    def tapered_capsule(
        self, a: Sequence[float], b: Sequence[float], r1: float, r2: float
    ) -> _SafeSDF3:
        return self._wrap(tapered_capsule(a, b, r1, r2), 1)

    def torus(
        self,
        major_radius: float,
        minor_radius: float,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        align: Any = None,
    ) -> _SafeSDF3:
        return self._wrap(
            torus(major_radius, minor_radius, center=center, align=align), 1
        )

    def exact_box(
        self,
        size: float | Sequence[float],
        y_or_center: float | Sequence[float] | None = None,
        z: float | None = None,
        *,
        center: Sequence[float] | None = None,
        align: Any = None,
    ) -> _SafeManifold:
        eff_size: float | Sequence[float] = size
        eff_center: Sequence[float] = (0.0, 0.0, 0.0) if center is None else center
        if y_or_center is not None:
            if (
                z is not None
                and isinstance(size, (int, float))
                and not isinstance(size, bool)
                and isinstance(y_or_center, (int, float))
                and not isinstance(y_or_center, bool)
                and isinstance(z, (int, float))
                and not isinstance(z, bool)
            ):
                eff_size = (float(size), float(y_or_center), float(z))
            elif z is None and center is None:
                eff_center = y_or_center  # type: ignore[assignment]
            else:
                raise ValueError(
                    "exact_box() accepts exact_box(size, center=...) or exact_box(sx, sy, sz, center=...)"
                )
        elif z is not None:
            raise ValueError("exact_box() requires both y and z when passing separate dimensions")
        sz = _as_vec3(eff_size, label="exact_box size")
        c = _as_vec3(eff_center, label="exact_box center")
        man = m3d.Manifold.cube(sz, True).translate(c)
        return _SafeManifold(_align_manifold(man, align, c))

    def exact_cylinder(
        self,
        radius: float,
        height: float,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        align: Any = None,
        quality: int = 32,
    ) -> _SafeManifold:
        r = float(radius)
        h = float(height)
        if r <= 0.0 or h <= 0.0:
            raise ValueError(f"exact_cylinder radius and height must be positive, got r={r}, h={h}")
        c = _as_vec3(center, label="exact_cylinder center")
        q = _clamp_quality(quality)
        man = m3d.Manifold.cylinder(h, r, r, q, True).translate(c)
        return _SafeManifold(_align_manifold(man, align, c))

    def exact_sphere(
        self,
        radius: float,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        align: Any = None,
        quality: int = 32,
    ) -> _SafeManifold:
        r = float(radius)
        if r <= 0.0:
            raise ValueError(f"exact_sphere radius must be positive, got {r}")
        c = _as_vec3(center, label="exact_sphere center")
        q = _clamp_quality(quality)
        man = m3d.Manifold.sphere(r, q).translate(c)
        return _SafeManifold(_align_manifold(man, align, c))

    def plane(
        self,
        normal: Sequence[float] = (0.0, 0.0, 1.0),
        point: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> _SafeSDF3:
        return self._wrap(plane(normal=normal, point=point), 1)

    def slab(
        self,
        x0: float | None = None,
        x1: float | None = None,
        y0: float | None = None,
        y1: float | None = None,
        z0: float | None = None,
        z1: float | None = None,
    ) -> _SafeSDF3:
        return self._wrap(slab(x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1), 1)

    def revolve(
        self,
        profile_rz: Sequence[Sequence[float]],
        *,
        close_to_axis: bool = True,
        smooth_profile: bool = False,
        samples_per_seg: int = 6,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        align: Any = None,
    ) -> _SafeSDF3:
        pts = _validate_2d_points_bounded(
            profile_rz,
            limit=_MAX_PROFILE_POINTS,
            label="sdf.revolve profile_rz",
        )
        if isinstance(samples_per_seg, bool) or not isinstance(
            samples_per_seg, (int, float)
        ):
            raise _SandboxAbort("samples_per_seg must be an int")
        clamped_samples = max(
            1, min(int(samples_per_seg), _MAX_PROFILE_SAMPLES_PER_SEG)
        )
        edge_count = len(pts) * clamped_samples if smooth_profile else len(pts)
        if edge_count > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"sdf.revolve sampled profile ({edge_count} edges) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        cost = max(1, edge_count)
        return self._wrap(
            revolve(
                pts,
                close_to_axis=bool(close_to_axis),
                smooth_profile=bool(smooth_profile),
                samples_per_seg=clamped_samples,
                center=_as_vec3(center, label="revolve center"),
                align=align,
            ),
            cost,
        )

    def extrude_polygon(
        self,
        points_2d: Sequence[Sequence[float]],
        height: float,
        *,
        bevel: float = 0.0,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        align: Any = None,
    ) -> _SafeSDF3:
        pts = _validate_2d_points_bounded(
            points_2d,
            limit=_MAX_PROFILE_POINTS,
            label="sdf.extrude_polygon points_2d",
        )
        cost = max(1, len(pts))
        return self._wrap(
            extrude_polygon(
                pts,
                float(height),
                bevel=float(bevel),
                center=_as_vec3(center, label="extrude_polygon center"),
                align=align,
            ),
            cost,
        )

    def loft_sections(
        self,
        sections: Sequence[Mapping[str, Any]],
        *,
        interp: str = "catmull_rom",
        center: Sequence[float] = (0.0, 0.0, 0.0),
        align: Any = None,
    ) -> _SafeSDF3:
        raw_secs = _materialize_bounded(
            sections,
            limit=_MAX_LOFT_SECTIONS,
            label="sdf.loft_sections sections",
        )
        clean_secs: list[dict[str, Any]] = []
        total_cost = 1
        for idx, sec in enumerate(raw_secs):
            if not isinstance(sec, Mapping):
                raise OrganicMeshError(
                    f"loft_sections[{idx}] must be a dict, got {type(sec).__name__}"
                )
            sec_copy = dict(sec)
            if "polygon" in sec_copy:
                poly_pts = _validate_2d_points_bounded(
                    sec_copy["polygon"],
                    limit=_MAX_PROFILE_POINTS,
                    label=f"sdf.loft_sections[{idx}]['polygon']",
                )
                sec_copy["polygon"] = poly_pts
                total_cost += max(1, len(poly_pts))
            else:
                total_cost += 1
            if "offset" in sec_copy:
                sec_copy["offset"] = _as_vec2(
                    sec_copy["offset"], label=f"loft_sections[{idx}]['offset']"
                )
            if "ellipse" in sec_copy:
                sec_copy["ellipse"] = _as_vec2(
                    sec_copy["ellipse"], label=f"loft_sections[{idx}]['ellipse']"
                )
            if "rect" in sec_copy:
                sec_copy["rect"] = _as_vec2(
                    sec_copy["rect"], label=f"loft_sections[{idx}]['rect']"
                )
            if total_cost > _MAX_SDF_NODES:
                raise _SandboxAbort(
                    f"sdf.loft_sections expression cost ({total_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
                )
            clean_secs.append(sec_copy)
        return self._wrap(
            loft_sections(
                clean_secs,
                interp=interp,
                center=_as_vec3(center, label="loft_sections center"),
                align=align,
            ),
            total_cost,
        )

    def spline_tube(
        self,
        points: Sequence[Sequence[float]],
        radius: float = 10.0,
        radii: Sequence[float] | None = None,
        closed: bool = False,
        smooth_k: float = 0.0,
        samples_per_seg: int = 6,
    ) -> _SafeSDF3:
        pts = _materialize_bounded(
            points, limit=_MAX_SPLINE_POINTS, label="sdf.spline_tube points"
        )
        eff_radii = (
            None
            if radii is None
            else _materialize_bounded(
                radii, limit=_MAX_SPLINE_POINTS, label="sdf.spline_tube radii"
            )
        )
        if isinstance(samples_per_seg, bool) or not isinstance(
            samples_per_seg, (int, float)
        ):
            raise _SandboxAbort("samples_per_seg must be an int")
        clamped_samples = max(1, min(int(samples_per_seg), _MAX_SPLINE_SAMPLES_PER_SEG))
        num_segs = len(pts) if closed else max(1, len(pts) - 1)
        cost = max(1, num_segs * clamped_samples)
        if cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"sdf.spline_tube expression cost ({cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(
            spline_tube(
                pts,
                radius=radius,
                radii=eff_radii,
                closed=bool(closed),
                smooth_k=smooth_k,
                samples_per_seg=clamped_samples,
            ),
            cost,
        )

    def gyroid(self, period: float = 20.0, thickness: float = 3.0) -> _SafeSDF3:
        return self._wrap(gyroid(period=period, thickness=thickness), 1)

    def schwarz_p(self, period: float = 20.0, thickness: float = 3.0) -> _SafeSDF3:
        return self._wrap(schwarz_p(period=period, thickness=thickness), 1)

    def diamond_tpms(self, period: float = 20.0, thickness: float = 3.0) -> _SafeSDF3:
        return self._wrap(diamond_tpms(period=period, thickness=thickness), 1)

    def smooth_union(self, a: _SafeSDF3, b: _SafeSDF3, k: float) -> _SafeSDF3:
        raw_a, cost_a = _unwrap_sdf3_with_cost(a)
        raw_b, cost_b = _unwrap_sdf3_with_cost(b)
        new_cost = cost_a + cost_b + 1
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"SDF expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(smooth_union(raw_a, raw_b, k=float(k)), new_cost)

    def smooth_diff(self, a: _SafeSDF3, b: _SafeSDF3, k: float) -> _SafeSDF3:
        raw_a, cost_a = _unwrap_sdf3_with_cost(a)
        raw_b, cost_b = _unwrap_sdf3_with_cost(b)
        new_cost = cost_a + cost_b + 1
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"SDF expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(smooth_diff(raw_a, raw_b, k=float(k)), new_cost)

    def smooth_intersect(self, a: _SafeSDF3, b: _SafeSDF3, k: float) -> _SafeSDF3:
        raw_a, cost_a = _unwrap_sdf3_with_cost(a)
        raw_b, cost_b = _unwrap_sdf3_with_cost(b)
        new_cost = cost_a + cost_b + 1
        if new_cost > _MAX_SDF_NODES:
            raise _SandboxAbort(
                f"SDF expression graph cost ({new_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
            )
        return self._wrap(smooth_intersect(raw_a, raw_b, k=float(k)), new_cost)

    def union_all(
        self, shapes: Sequence[_SafeSDF3], k: float = 0.0
    ) -> _SafeSDF3:
        items = _materialize_bounded(
            shapes, limit=_MAX_UNION_SHAPES, label="sdf.union_all shapes"
        )
        raw_shapes: list[SDF3] = []
        total_cost = 1
        for s in items:
            raw_s, c = _unwrap_sdf3_with_cost(s)
            total_cost += c
            if total_cost > _MAX_SDF_NODES:
                raise _SandboxAbort(
                    f"sdf.union_all expression cost ({total_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
                )
            raw_shapes.append(raw_s)
        return self._wrap(union_all(raw_shapes, k=float(k)), total_cost)

    def stack(
        self,
        shapes: Sequence[_SafeSDF3],
        *,
        axis: str = "z",
        overlap: float = 0.0,
        k: float = 0.0,
        start: float = 0.0,
        align_other: str | None = "center",
    ) -> _SafeSDF3:
        items = _materialize_bounded(
            shapes, limit=_MAX_UNION_SHAPES, label="sdf.stack shapes"
        )
        raw_shapes: list[SDF3] = []
        total_cost = 1
        for s in items:
            raw_s, c = _unwrap_sdf3_with_cost(s)
            total_cost += c + 1
            if total_cost > _MAX_SDF_NODES:
                raise _SandboxAbort(
                    f"sdf.stack expression cost ({total_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
                )
            raw_shapes.append(raw_s)
        return self._wrap(
            stack(
                raw_shapes,
                axis=axis,
                overlap=float(overlap),
                k=float(k),
                start=float(start),
                align_other=align_other,
            ),
            total_cost,
        )

    def stack_z(
        self,
        shapes: Sequence[_SafeSDF3],
        *,
        overlap: float = 0.0,
        k: float = 0.0,
        z0: float = 0.0,
        center_xy: bool = True,
    ) -> _SafeSDF3:
        items = _materialize_bounded(
            shapes, limit=_MAX_UNION_SHAPES, label="sdf.stack_z shapes"
        )
        raw_shapes: list[SDF3] = []
        total_cost = 1
        for s in items:
            raw_s, c = _unwrap_sdf3_with_cost(s)
            total_cost += c + 1
            if total_cost > _MAX_SDF_NODES:
                raise _SandboxAbort(
                    f"sdf.stack_z expression cost ({total_cost}) exceeds sandbox limit ({_MAX_SDF_NODES})"
                )
            raw_shapes.append(raw_s)
        return self._wrap(
            stack_z(
                raw_shapes,
                overlap=float(overlap),
                k=float(k),
                z0=float(z0),
                center_xy=bool(center_xy),
            ),
            total_cost,
        )

    def to_manifold(
        self,
        shape: _SafeSDF3,
        box: _SafeBounds3 | Mapping[str, Any] | Sequence[Sequence[float]] | None = None,
        *,
        resolution: int | None = None,
        clip_to_box: bool | None = None,
        simplify_tol_mm: float | None = None,
        max_tris: int | None = None,
        narrow_band: bool | None = None,
        project_steps: int | None = None,
        keep_largest_component: bool = False,
    ) -> _SafeManifold:
        deadline = object.__getattribute__(self, "_deadline")
        if time.monotonic() > deadline:
            raise _SandboxAbort("SDF script exceeded wall-clock timeout")

        call_counter = object.__getattribute__(self, "_to_manifold_calls")
        call_counter[0] += 1
        if call_counter[0] > _MAX_TO_MANIFOLD_CALLS:
            raise _SandboxAbort(
                f"sdf.to_manifold() call count exceeds sandbox limit ({_MAX_TO_MANIFOLD_CALLS})"
            )

        default_box = object.__getattribute__(self, "_default_box")
        default_res = object.__getattribute__(self, "_default_resolution")
        default_clip = object.__getattribute__(self, "_default_clip_to_box")
        default_tol = object.__getattribute__(self, "_default_simplify_tol_mm")
        default_max_tris = object.__getattribute__(self, "_default_max_tris")
        default_nb = object.__getattribute__(self, "_default_narrow_band")
        default_proj = object.__getattribute__(self, "_default_project_steps")

        raw_sdf = _unwrap_sdf3(shape)
        eff_box = default_box if box is None else box
        if eff_box is None:
            bmin: tuple[float, float, float] | None = None
            bmax: tuple[float, float, float] | None = None
            eff_clip = False if clip_to_box is None else bool(clip_to_box)
        else:
            bmin, bmax = _extract_box_bounds(eff_box)
            eff_clip = default_clip if clip_to_box is None else bool(clip_to_box)

        eff_res = (
            default_res
            if resolution is None
            else max(_MIN_RESOLUTION, min(int(resolution), _MAX_RESOLUTION))
        )
        eff_tol = default_tol if simplify_tol_mm is None else max(0.0, float(simplify_tol_mm))
        if max_tris is None:
            eff_max_tris = default_max_tris
        elif default_max_tris > 0:
            eff_max_tris = max(1, min(int(max_tris), default_max_tris))
        else:
            eff_max_tris = max(0, int(max_tris))
        eff_nb = default_nb if narrow_band is None else bool(narrow_band)
        eff_proj = (
            default_proj
            if project_steps is None
            else max(0, min(int(project_steps), 8))
        )

        try:
            man = sdf_to_manifold(
                raw_sdf,
                bmin,
                bmax,
                resolution=eff_res,
                max_resolution=_MAX_RESOLUTION,
                clip_to_box=eff_clip,
                simplify_tol_mm=eff_tol,
                max_tris=eff_max_tris,
                narrow_band=eff_nb,
                project_steps=eff_proj,
                keep_largest_component=bool(keep_largest_component),
            )
        except RecursionError as exc:
            raise _SandboxAbort(
                "SDF expression tree exceeded maximum recursion depth"
            ) from exc

        if time.monotonic() > deadline:
            raise _SandboxAbort("SDF script exceeded wall-clock timeout")
        return _SafeManifold(man)

    def __getattr__(self, name: str) -> Any:
        raise _SandboxAbort(
            f"Access to sdf.{name!r} is not allowed in SDF sandbox"
        )


# ---------------------------------------------------------------------------
# Script Execution & Declarative Preset Evaluation
# ---------------------------------------------------------------------------


def _finalize_manifold(
    man: m3d.Manifold,
    bmin: tuple[float, float, float] | None,
    bmax: tuple[float, float, float] | None,
    *,
    clip_to_box: bool,
    simplify_tol_mm: float,
    max_tris: int,
) -> m3d.Manifold:
    res = man

    if bmin is not None and bmax is not None:
        ext = (bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])
        if clip_to_box:
            clip_cube = m3d.Manifold.cube(ext, False).translate(bmin)
            res = res ^ clip_cube
    else:
        bb = res.bounding_box()
        ext = (
            max(1.0, float(bb[3] - bb[0])),
            max(1.0, float(bb[4] - bb[1])),
            max(1.0, float(bb[5] - bb[2])),
        )

    if max_tris > 0 and res.num_tri() > max_tris:
        max_tol = max(ext) * 0.015
        cur_tol = max(float(simplify_tol_mm), 0.05)
        while res.num_tri() > max_tris and cur_tol < max_tol:
            cur_tol = min(cur_tol * 1.8, max_tol)
            simplified = res.simplify(cur_tol)
            if simplified.status() == m3d.Error.NoError and simplified.num_tri() > 0:
                res = simplified
            else:
                break

    if (
        res.status() != m3d.Error.NoError
        or res.num_tri() == 0
        or res.volume() <= 0.0
    ):
        raise OrganicMeshError(
            f"SDF script produced invalid or empty Manifold (status={res.status()}, tris={res.num_tri()})"
        )

    mesh = res.to_mesh()
    if mesh.vert_properties.shape[0] == 0 or not np.all(
        np.isfinite(mesh.vert_properties[:, :3])
    ):
        raise OrganicMeshError("SDF script produced Manifold with non-finite vertices")

    return res


def _copy_box_dict(box_map: Mapping[str, Any]) -> dict[str, Any]:
    copied: dict[str, Any] = {}
    for key, val in box_map.items():
        if isinstance(val, (list, tuple)):
            copied[key] = tuple(float(v) for v in val)
        else:
            copied[key] = val
    return copied


def _is_missing_box_error(exc: Exception, script: str) -> bool:
    """Return True iff *exc* is a NoneType access on ``box`` in user script source."""
    is_box_subscript = (
        isinstance(exc, TypeError)
        and "'NoneType' object is not subscriptable" in str(exc)
    )
    is_box_mapping_attr = False
    if (
        isinstance(exc, AttributeError)
        and "'NoneType' object has no attribute" in str(exc)
    ):
        attr_name = getattr(exc, "name", None)
        if isinstance(attr_name, str):
            is_box_mapping_attr = attr_name in _BOX_MAPPING_ATTRS
        else:
            is_box_mapping_attr = any(
                f"'{attr}'" in str(exc) for attr in _BOX_MAPPING_ATTRS
            )
    if not (is_box_subscript or is_box_mapping_attr):
        return False

    tb = exc.__traceback__
    deepest_lineno: int | None = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == _SCRIPT_FILENAME:
            deepest_lineno = tb.tb_lineno
        tb = tb.tb_next

    if deepest_lineno is None or deepest_lineno < 1:
        return False
    lines = script.splitlines()
    if deepest_lineno > len(lines):
        return False
    return bool(_BOX_IDENT_RE.search(lines[deepest_lineno - 1]))


def _execute_sdf_script_with_sdf(
    script: str,
    params: Mapping[str, Any] | None = None,
    box: Mapping[str, Any] | None = None,
    *,
    resolution: int = 72,
    clip_to_box: bool = False,
    simplify_tol_mm: float = 0.05,
    max_tris: int = 40_000,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    narrow_band: bool = True,
    project_steps: int = 2,
    keep_largest_component: bool = False,
) -> tuple[m3d.Manifold, dict[str, Any], SDF3 | None]:
    """Validate and execute a sandboxed script, returning ``(manifold, stats, organic_sdf)``."""
    tree = validate_sdf_script_ast(script)
    rewritten = _SandboxOpRewriter().visit(tree)
    ast.fix_missing_locations(rewritten)
    compiled = compile(rewritten, _SCRIPT_FILENAME, "exec")

    if box is None:
        bmin: tuple[float, float, float] | None = None
        bmax: tuple[float, float, float] | None = None
        safe_box: dict[str, Any] | None = None
    else:
        bmin, bmax = _extract_box_bounds(box)
        safe_box = _copy_box_dict(box)
    safe_params = copy.deepcopy(dict(params)) if params is not None else {}

    eff_res = max(_MIN_RESOLUTION, min(int(resolution), _MAX_RESOLUTION))
    deadline = time.monotonic() + max(0.01, float(timeout_s))

    sdf_ns = _SafeSdfNamespace(
        default_box=safe_box,
        default_resolution=eff_res,
        default_clip_to_box=clip_to_box,
        default_simplify_tol_mm=simplify_tol_mm,
        default_max_tris=max_tris,
        default_narrow_band=narrow_band,
        default_project_steps=project_steps,
        deadline=deadline,
    )
    m3d_ns = _SafeManifoldNamespace()

    exec_globals: dict[str, Any] = {
        "__builtins__": _make_restricted_builtins(),
        "__name__": "__koicad_sdf_script__",
        "__sdf_pow__": _safe_pow,
        "__sdf_mul__": _safe_mul,
        "__sdf_add__": _safe_add,
        "__sdf_sub__": _safe_sub,
        "__sdf_mod__": _safe_mod,
        "__sdf_fstr__": _safe_fstr,
        "__sdf_fval__": _safe_fval,
        "__sdf_get_translate__": _safe_get_translate,
        "__sdf_get_center__": _safe_get_center,
        "__sdf_call__": _safe_call,
        "__sdf_build_seq__": _safe_build_seq,
        "__sdf_aug_item__": _safe_aug_item,
    }

    steps = 0
    call_depth = 0
    aborted = False
    abort_reason = ""

    def _trigger_abort(reason: str) -> None:
        nonlocal aborted, abort_reason
        aborted = True
        abort_reason = reason
        raise _SandboxAbort(reason)

    def _local_trace(frame: Any, event: str, arg: Any) -> Any:
        nonlocal steps, call_depth, aborted, abort_reason
        if (
            event == "exception"
            and isinstance(arg, tuple)
            and len(arg) >= 2
            and isinstance(arg[1], _SandboxAbort)
        ):
            aborted = True
            abort_reason = str(arg[1])
        if event == "return":
            call_depth = max(0, call_depth - 1)
        steps += 1
        if steps > _MAX_TRACE_STEPS:
            _trigger_abort(
                f"SDF script exceeded maximum execution step budget ({_MAX_TRACE_STEPS})"
            )
        if (steps & 255) == 0 and time.monotonic() > deadline:
            _trigger_abort("SDF script exceeded wall-clock timeout")
        return _local_trace

    def _global_trace(frame: Any, event: str, arg: Any) -> Any:
        nonlocal steps, call_depth
        if frame.f_code.co_filename != _SCRIPT_FILENAME:
            return None
        if event == "call":
            call_depth += 1
            if call_depth > _MAX_RECURSION_DEPTH:
                _trigger_abort(
                    f"SDF script exceeded maximum recursion depth ({_MAX_RECURSION_DEPTH})"
                )
        steps += 1
        if steps > _MAX_TRACE_STEPS:
            _trigger_abort(
                f"SDF script exceeded maximum execution step budget ({_MAX_TRACE_STEPS})"
            )
        if time.monotonic() > deadline:
            _trigger_abort("SDF script exceeded wall-clock timeout")
        return _local_trace

    prev_trace = sys.gettrace()
    result: Any = None
    try:
        sys.settrace(_global_trace)

        exec(compiled, exec_globals)
        build_fn = exec_globals.get("build")
        if not callable(build_fn):
            _trigger_abort(
                "SDF script must define a callable 'build(sdf, m3d, params, box)' function"
            )
        result = build_fn(sdf_ns, m3d_ns, safe_params, safe_box)
    except _SandboxAbort as exc:
        raise SdfSandboxViolationError(str(exc)) from None
    except SdfSandboxViolationError:
        raise
    except RecursionError as exc:
        raise SdfSandboxViolationError(
            f"SDF script exceeded maximum recursion depth ({_MAX_RECURSION_DEPTH})"
        ) from exc
    except OrganicMeshError:
        raise
    except Exception as exc:
        if box is None and _is_missing_box_error(exc, script):
            raise OrganicMeshError(
                "SDF script attempted to index or read 'box', but box=None was provided. "
                "Pass --box x0,y0,z0,x1,y1,z1 (or box={'min': ..., 'max': ...}) to run this script."
            ) from None
        raise OrganicMeshError(
            f"SDF script execution failed: {_safe_repr(exc)}"
        ) from None
    finally:
        sys.settrace(prev_trace)

    if aborted:
        raise SdfSandboxViolationError(
            abort_reason or "SDF script violated sandbox execution limits"
        )

    if time.monotonic() > deadline:
        raise SdfSandboxViolationError("SDF script exceeded wall-clock timeout")

    eff_clip = False if (bmin is None and bmax is None) else clip_to_box

    if isinstance(result, _SafePartBuilder):
        cur_sdf_proxy = object.__getattribute__(result, "_mesh_current")
        if cur_sdf_proxy is None:
            cur_sdf_proxy = object.__getattribute__(result, "_current")
        exact_ops = list(object.__getattribute__(result, "_exact_ops"))
        if cur_sdf_proxy is None and not exact_ops:
            raise OrganicMeshError("Returned Part is empty; add at least one SDF3 or Manifold.")
        man: m3d.Manifold | None = None
        stats: dict[str, Any] = {}
        organic_sdf: SDF3 | None = None
        if cur_sdf_proxy is not None:
            raw_sdf = _unwrap_sdf3(cur_sdf_proxy)
            organic_sdf = raw_sdf
            try:
                man, stats = sdf_to_manifold_with_stats(
                    raw_sdf,
                    bmin,
                    bmax,
                    resolution=eff_res,
                    max_resolution=_MAX_RESOLUTION,
                    clip_to_box=eff_clip if not exact_ops else False,
                    simplify_tol_mm=simplify_tol_mm,
                    max_tris=max_tris,
                    narrow_band=narrow_band,
                    project_steps=project_steps,
                    keep_largest_component=bool(keep_largest_component) if not exact_ops else False,
                )
            except RecursionError as exc:
                raise SdfSandboxViolationError(
                    "SDF expression tree exceeded maximum recursion depth"
                ) from exc
        for op, operand in exact_ops:
            if op == "add":
                man = operand if man is None else (man + operand)
            elif op == "sub":
                if man is None:
                    raise OrganicMeshError("Cannot apply exact subtraction to an empty Part")
                man = man - operand
            elif op == "intersect":
                if man is None:
                    raise OrganicMeshError("Cannot apply exact intersection to an empty Part")
                man = man ^ operand
            elif op == "trim_plane":
                if man is None:
                    raise OrganicMeshError("Cannot apply trim_plane to an empty Part")
                normal, offset = operand
                man = man.trim_by_plane(normal, offset)
        assert man is not None
        final_man = _finalize_manifold(
            man,
            bmin,
            bmax,
            clip_to_box=eff_clip,
            simplify_tol_mm=simplify_tol_mm if not exact_ops else 0.0,
            max_tris=max_tris,
        )
        parts = final_man.decompose()
        raw_num = int(len(parts))
        part_vols = sorted((float(p.volume()) for p in parts), reverse=True)
        warnings_list: list[str] = list(stats.get("warnings", []))
        if exact_ops:
            warnings_list = [
                w
                for w in warnings_list
                if not (w.startswith("Mesh has ") or w.startswith("Removed "))
            ]
            if raw_num > 1:
                total_vol = sum(part_vols)
                largest_pct = (100.0 * part_vols[0] / total_vol) if total_vol > 0.0 else 0.0
                if keep_largest_component:
                    final_man = max(parts, key=lambda p: float(p.volume()))
                    parts = [final_man]
                    warnings_list.append(
                        f"Removed {raw_num - 1} disconnected fragment(s) "
                        f"(kept largest component representing {largest_pct:.1f}% of volume)."
                    )
                else:
                    warnings_list.append(
                        f"Mesh has {raw_num} disconnected components "
                        f"(largest={largest_pct:.1f}% of volume); check thin walls or pass "
                        "keep_largest_component=True."
                    )
            stats["raw_num_components"] = raw_num
            stats["component_volumes_mm3"] = [round(v, 3) for v in part_vols[:16]]
        elif keep_largest_component and raw_num > 1:
            final_man = max(parts, key=lambda p: float(p.volume()))
            parts = [final_man]
        stats["warnings"] = warnings_list
        stats["num_components"] = int(len(parts))
        stats.setdefault("raw_num_components", raw_num)
        return final_man, stats, organic_sdf

    if isinstance(result, (_SafeSDF3, SDF3)):
        raw_sdf = _unwrap_sdf3(result)
        try:
            man, stats = sdf_to_manifold_with_stats(
                raw_sdf,
                bmin,
                bmax,
                resolution=eff_res,
                max_resolution=_MAX_RESOLUTION,
                clip_to_box=eff_clip,
                simplify_tol_mm=simplify_tol_mm,
                max_tris=max_tris,
                narrow_band=narrow_band,
                project_steps=project_steps,
                keep_largest_component=bool(keep_largest_component),
            )
            return man, stats, raw_sdf
        except RecursionError as exc:
            raise SdfSandboxViolationError(
                "SDF expression tree exceeded maximum recursion depth"
            ) from exc

    if isinstance(result, (_SafeManifold, m3d.Manifold)):
        raw_man = _unwrap_manifold(result)
        final_man = _finalize_manifold(
            raw_man,
            bmin,
            bmax,
            clip_to_box=eff_clip,
            simplify_tol_mm=simplify_tol_mm,
            max_tris=max_tris,
        )
        parts = final_man.decompose()
        raw_num = int(len(parts))
        warnings: list[str] = []
        if keep_largest_component and raw_num > 1:
            final_man = max(parts, key=lambda p: float(p.volume()))
            parts = [final_man]
            warnings.append(f"Removed {raw_num - 1} disconnected fragment(s).")
        elif raw_num > 1:
            warnings.append(f"Mesh has {raw_num} disconnected components.")
        return (
            final_man,
            {
                "num_components": int(len(parts)),
                "raw_num_components": raw_num,
                "warnings": warnings,
            },
            None,
        )

    raise OrganicMeshError(
        f"build() must return an SDF3, Part, or Manifold, got {type(result).__name__}"
    )


def execute_sdf_script_with_stats(
    script: str,
    params: Mapping[str, Any] | None = None,
    box: Mapping[str, Any] | None = None,
    *,
    resolution: int = 72,
    clip_to_box: bool = False,
    simplify_tol_mm: float = 0.05,
    max_tris: int = 40_000,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    narrow_band: bool = True,
    project_steps: int = 2,
    keep_largest_component: bool = False,
) -> tuple[m3d.Manifold, dict[str, Any]]:
    """Validate and execute a sandboxed SDF/Manifold script, returning ``(manifold, stats)``."""
    man, stats, _sdf = _execute_sdf_script_with_sdf(
        script,
        params=params,
        box=box,
        resolution=resolution,
        clip_to_box=clip_to_box,
        simplify_tol_mm=simplify_tol_mm,
        max_tris=max_tris,
        timeout_s=timeout_s,
        narrow_band=narrow_band,
        project_steps=project_steps,
        keep_largest_component=keep_largest_component,
    )
    return man, stats


def execute_sdf_script(
    script: str,
    params: Mapping[str, Any] | None = None,
    box: Mapping[str, Any] | None = None,
    *,
    resolution: int = 72,
    clip_to_box: bool = False,
    simplify_tol_mm: float = 0.05,
    max_tris: int = 40_000,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    narrow_band: bool = True,
    project_steps: int = 2,
    keep_largest_component: bool = False,
) -> m3d.Manifold:
    """Validate and execute a sandboxed SDF/Manifold script, returning a watertight Manifold."""
    man, _stats = execute_sdf_script_with_stats(
        script,
        params=params,
        box=box,
        resolution=resolution,
        clip_to_box=clip_to_box,
        simplify_tol_mm=simplify_tol_mm,
        max_tris=max_tris,
        timeout_s=timeout_s,
        narrow_band=narrow_band,
        project_steps=project_steps,
        keep_largest_component=keep_largest_component,
    )
    return man


def _require_finite_float(val: Any, *, name: str) -> float:
    if isinstance(val, bool):
        raise OrganicMeshError(f"{name} must be a finite number, got bool")
    f = float(val)
    if not math.isfinite(f):
        raise OrganicMeshError(f"{name} must be finite, got {val!r}")
    return f


def evaluate_sdf_preset(
    preset: str,
    options: Mapping[str, Any],
    box_min: Sequence[float],
    box_max: Sequence[float],
    *,
    resolution: int = 72,
    clip_to_box: bool | None = None,
    simplify_tol_mm: float = 0.05,
    max_tris: int = 40_000,
) -> m3d.Manifold:
    """Evaluate a declarative SDF preset ('gyroid', 'schwarz_p', 'diamond_tpms', 'spline_tube')."""
    if not isinstance(preset, str):
        raise OrganicMeshError(
            f"SDF preset must be a string, got {type(preset).__name__}"
        )
    key = preset.strip().lower()
    if key not in SUPPORTED_SDF_PRESETS:
        raise OrganicMeshError(
            f"Unsupported SDF preset {preset!r}; supported presets: {sorted(SUPPORTED_SDF_PRESETS)}"
        )

    opts = options if options is not None else {}

    try:
        if key in _TPMS_PRESETS:
            period_mm = _require_finite_float(
                opts.get("period_mm", opts.get("period", 24.0)),
                name="period_mm",
            )
            thickness_mm = _require_finite_float(
                opts.get("thickness_mm", opts.get("thickness", 3.5)),
                name="thickness_mm",
            )
            if key == "gyroid":
                shape = gyroid(period=period_mm, thickness=thickness_mm)
            elif key == "schwarz_p":
                shape = schwarz_p(period=period_mm, thickness=thickness_mm)
            else:
                shape = diamond_tpms(period=period_mm, thickness=thickness_mm)
            eff_clip = True if clip_to_box is None else bool(clip_to_box)
        else:
            raw_points = opts.get("points")
            if not isinstance(raw_points, (list, tuple)) or len(raw_points) < 2:
                raise OrganicMeshError(
                    "spline_tube preset requires options['points'] with at least 2 3D points"
                )
            if len(raw_points) > _MAX_SPLINE_POINTS:
                raise OrganicMeshError(
                    f"spline_tube preset exceeds maximum point count ({_MAX_SPLINE_POINTS})"
                )
            radius_mm = _require_finite_float(
                opts.get("radius_mm", opts.get("radius", 10.0)),
                name="radius_mm",
            )
            radii = opts.get("radii")
            if radii is not None:
                if not isinstance(radii, (list, tuple)):
                    raise OrganicMeshError(
                        "spline_tube radii must be a list or tuple of numbers"
                    )
                if len(radii) > _MAX_SPLINE_POINTS:
                    raise OrganicMeshError(
                        f"spline_tube preset radii exceeds maximum length ({_MAX_SPLINE_POINTS})"
                    )
            closed = bool(opts.get("closed", False))
            smooth_k = _require_finite_float(
                opts.get("smooth_k", 0.0), name="smooth_k"
            )
            samples_per_seg_raw = opts.get("samples_per_seg", 6)
            if (
                isinstance(samples_per_seg_raw, bool)
                or not isinstance(samples_per_seg_raw, (int, float))
                or not math.isfinite(samples_per_seg_raw)
            ):
                raise OrganicMeshError(
                    "spline_tube samples_per_seg must be a finite integer"
                )
            samples_per_seg = max(
                1,
                min(int(samples_per_seg_raw), _MAX_SPLINE_SAMPLES_PER_SEG),
            )
            shape = spline_tube(
                raw_points,
                radius=radius_mm,
                radii=radii,
                closed=closed,
                smooth_k=smooth_k,
                samples_per_seg=samples_per_seg,
            )
            if opts.get("mirror_x"):
                mx_center = _require_finite_float(
                    opts.get("mirror_x_center", 0.0), name="mirror_x_center"
                )
                shape = shape.mirror(axis="x", center=mx_center)
            if opts.get("mirror_y"):
                my_center = _require_finite_float(
                    opts.get("mirror_y_center", 0.0), name="mirror_y_center"
                )
                shape = shape.mirror(axis="y", center=my_center)
            eff_clip = False if clip_to_box is None else bool(clip_to_box)
    except OrganicMeshError:
        raise
    except (ValueError, TypeError, OverflowError) as exc:
        raise OrganicMeshError(
            f"Invalid options for SDF preset {key!r}: {exc}"
        ) from exc

    eff_res = max(_MIN_RESOLUTION, min(int(resolution), _MAX_RESOLUTION))
    return sdf_to_manifold(
        shape,
        box_min,
        box_max,
        resolution=eff_res,
        max_resolution=_MAX_RESOLUTION,
        clip_to_box=eff_clip,
        simplify_tol_mm=simplify_tol_mm,
        max_tris=max_tris,
    )
