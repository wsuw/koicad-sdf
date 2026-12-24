"""Release-readiness TDD tests for koicad-sdf v2.1.0."""

from __future__ import annotations

import subprocess
import sys
import warnings

import manifold3d as m3d
import pytest

import koicad_sdf as ksdf
from koicad_sdf import (
    Align,
    Part,
    execute_sdf_script_with_stats,
    get_sdk_reference,
    sdf_to_manifold,
)


def test_package_exposes_version() -> None:
    import tomllib
    from pathlib import Path

    pyproject = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8"))
    expected = pyproject["project"]["version"]
    assert hasattr(ksdf, "__version__")
    assert ksdf.__version__ == expected
    assert get_sdk_reference()["engine"]["version"] == ksdf.__version__


def test_top_level_exact_manifold_primitives_parity() -> None:
    cyl = ksdf.exact_cylinder(10.0, 30.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    assert isinstance(cyl, m3d.Manifold)
    bb = cyl.bounding_box()
    assert bb[2] == pytest.approx(0.0, abs=1e-4)
    assert bb[5] == pytest.approx(30.0, abs=1e-4)
    assert bb[3] - bb[0] == pytest.approx(20.0, abs=0.2)

    bx = ksdf.exact_box(40.0, 20.0, 10.0, align=(Align.MIN, Align.CENTER, Align.MIN))
    assert isinstance(bx, m3d.Manifold)
    bbb = bx.bounding_box()
    assert bbb[0] == pytest.approx(0.0, abs=1e-4)
    assert bbb[3] == pytest.approx(40.0, abs=1e-4)
    assert bbb[2] == pytest.approx(0.0, abs=1e-4)
    assert bbb[5] == pytest.approx(10.0, abs=1e-4)

    sp = ksdf.exact_sphere(12.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    assert isinstance(sp, m3d.Manifold)
    sbb = sp.bounding_box()
    assert sbb[2] == pytest.approx(0.0, abs=0.2)
    assert sbb[5] == pytest.approx(24.0, abs=0.2)


def test_part_flat_bottom_and_clip_direct_and_sandbox() -> None:
    base = ksdf.cylinder(30.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    ring = ksdf.torus(28.0, 6.0, center=(0.0, 0.0, 2.0))
    with Part(k=5.0) as p:
        p.add(base)
        p.add(ring)
        p.flat_bottom(0.0)
    assert p.result.z_min == pytest.approx(0.0, abs=1e-6)

    script = """
def build(sdf, m3d, params, box):
    base = sdf.cylinder(30.0, 20.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN))
    ring = sdf.torus(28.0, 6.0, center=(0.0, 0.0, 2.0))
    with sdf.Part(k=5.0) as p:
        p.add(base)
        p.add(ring)
        p.flat_bottom(0.0)
        p.sub(sdf.exact_cylinder(8.0, 30.0, center=(0.0, 0.0, 10.0)))
    return p
"""
    man, stats = execute_sdf_script_with_stats(script, resolution=48)
    bb = man.bounding_box()
    assert bb[2] >= -0.05
    assert stats["num_components"] == 1


def test_python_m_entrypoint_and_cli_version() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "koicad_sdf", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert ksdf.__version__ in proc.stdout


def test_all_builtin_sdk_doc_examples_are_single_component_watertight() -> None:
    ref = get_sdk_reference()
    for name, code in ref["examples"].items():
        man, stats = execute_sdf_script_with_stats(code, resolution=64)
        assert man.status() == m3d.Error.NoError
        assert man.num_tri() > 0 and man.volume() > 0.0
        assert stats["num_components"] == 1, f"Example {name!r} had {stats['num_components']} components"
        assert stats["warnings"] == [], f"Example {name!r} emitted warnings: {stats['warnings']}"


def test_sdf_to_manifold_emits_no_pymcubes_deprecation_warning() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        man = sdf_to_manifold(ksdf.sphere(15.0), resolution=32)
    assert man.num_tri() > 0
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == [], f"Unexpected DeprecationWarnings: {[str(w.message) for w in dep_warnings]}"


def test_hybrid_bracket_example_through_holes_pierce_bottom() -> None:
    from pathlib import Path

    script = (
        Path(__file__).resolve().parent.parent / "examples" / "01_hybrid_bracket.py"
    ).read_text(encoding="utf-8")
    man, stats = execute_sdf_script_with_stats(script, resolution=64)
    assert stats["num_components"] == 1
    assert stats["warnings"] == []
    # Every mounting hole & center bore must pierce cleanly through z=0..2 (no blind bottom skin)
    for hx, hy in ((0.0, 0.0), (-30.0, -10.0), (30.0, -10.0), (-30.0, 14.0)):
        probe = m3d.Manifold.cube((2.0, 2.0, 2.5), True).translate((hx, hy, 1.0))
        assert (man ^ probe).volume() == pytest.approx(0.0, abs=1e-3), (
            f"Expected through-hole at ({hx}, {hy}) to pierce bottom cleanly"
        )

