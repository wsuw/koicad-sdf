from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_ROOTS = {
    "koicad",
    "koicad_sdk",
    "koicad_rig",
    "trimesh",
    "build123d",
    "OCP",
    "fastapi",
    "starlette",
    "google",
    "pydantic",
    "scipy",
    "shapely",
}

SDF_SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "koicad_sdf"


def test_koicad_sdf_package_exists() -> None:
    assert SDF_SRC_DIR.is_dir(), f"Missing standalone package directory: {SDF_SRC_DIR}"
    py_files = sorted(SDF_SRC_DIR.rglob("*.py"))
    assert py_files, "Expected Python source files under src/koicad_sdf/"


def test_koicad_sdf_has_no_forbidden_imports() -> None:
    py_files = sorted(SDF_SRC_DIR.rglob("*.py"))
    assert py_files, "Expected Python source files under src/koicad_sdf/"

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(SDF_SRC_DIR.parent.parent)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in FORBIDDEN_ROOTS:
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    root = node.module.split(".", 1)[0]
                    if root in FORBIDDEN_ROOTS:
                        violations.append(
                            f"{rel}:{node.lineno}: from {node.module} import ..."
                        )

    assert not violations, "Isolation violations in src/koicad_sdf:\n" + "\n".join(
        violations
    )
