from __future__ import annotations

import json
from pathlib import Path
import struct

import manifold3d as m3d
import numpy as np
import pytest

import koicad_sdf
from koicad_sdf.cli import main as cli_main
from koicad_sdf.docs import format_sdk_reference_markdown, get_sdk_reference
from koicad_sdf.exporters import export_glb, export_mesh, export_obj, export_stl


def _make_200_100_300_box_manifold() -> m3d.Manifold:
    """200x100x300 mm box: X in [-100, 100], Y in [-50, 50], Z in [0, 300]."""
    return m3d.Manifold.cube((200.0, 100.0, 300.0), True).translate((0.0, 0.0, 150.0))


def test_export_glb_stl_obj_valid_headers_and_coords(tmp_path: Path) -> None:
    man = _make_200_100_300_box_manifold()

    # 1. GLB export (meters, +Y up)
    glb_path = tmp_path / "box.glb"
    export_glb(man, glb_path)
    raw_glb = glb_path.read_bytes()
    assert len(raw_glb) >= 28
    magic, version, total_len = struct.unpack_from("<4sII", raw_glb, 0)
    assert magic == b"glTF"
    assert version == 2
    assert total_len == len(raw_glb)

    json_chunk_len, json_chunk_type = struct.unpack_from("<II", raw_glb, 12)
    assert json_chunk_type == 0x4E4F534A  # JSON
    assert json_chunk_len % 4 == 0
    gltf = json.loads(raw_glb[20 : 20 + json_chunk_len].decode("utf-8"))

    bin_offset = 20 + json_chunk_len
    bin_chunk_len, bin_chunk_type = struct.unpack_from("<II", raw_glb, bin_offset)
    assert bin_chunk_type == 0x004E4942  # BIN\0
    assert bin_chunk_len % 4 == 0
    assert bin_offset + 8 + bin_chunk_len == len(raw_glb)

    pos_acc_idx = gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
    nrm_acc_idx = gltf["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]
    idx_acc_idx = gltf["meshes"][0]["primitives"][0]["indices"]
    pos_acc = gltf["accessors"][pos_acc_idx]
    nrm_acc = gltf["accessors"][nrm_acc_idx]
    idx_acc = gltf["accessors"][idx_acc_idx]

    # With default crease_angle_deg=35, a sharp cube splits its 8 corners into 24 hard-normal vertices
    assert pos_acc["count"] == 24
    assert nrm_acc["count"] == 24
    assert idx_acc["count"] == man.num_tri() * 3
    np.testing.assert_allclose(pos_acc["min"], [-0.1, 0.0, -0.05], atol=1e-5)
    np.testing.assert_allclose(pos_acc["max"], [0.1, 0.3, 0.05], atol=1e-5)

    # 2. Binary STL export (mm, +Z up)
    stl_path = tmp_path / "box.stl"
    export_stl(man, stl_path)
    raw_stl = stl_path.read_bytes()
    assert len(raw_stl) == 84 + 50 * man.num_tri()
    (tri_count,) = struct.unpack_from("<I", raw_stl, 80)
    assert tri_count == man.num_tri()

    # Check STL vertex extents match native mm +Z up
    stl_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    recs = np.frombuffer(raw_stl[84:], dtype=stl_dtype)
    all_v = np.concatenate([recs["v0"], recs["v1"], recs["v2"]], axis=0)
    np.testing.assert_allclose(all_v.min(axis=0), [-100.0, -50.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(all_v.max(axis=0), [100.0, 50.0, 300.0], atol=1e-4)

    # 3. ASCII OBJ export (mm, +Z up)
    obj_path = tmp_path / "box.obj"
    export_obj(man, obj_path)
    lines = obj_path.read_text(encoding="utf-8").splitlines()
    v_lines = [ln for ln in lines if ln.startswith("v ")]
    vn_lines = [ln for ln in lines if ln.startswith("vn ")]
    f_lines = [ln for ln in lines if ln.startswith("f ")]
    assert len(v_lines) == 24
    assert len(vn_lines) == 24
    assert len(f_lines) == man.num_tri()
    obj_verts = np.array(
        [[float(tok) for tok in ln.split()[1:4]] for ln in v_lines],
        dtype=np.float64,
    )
    np.testing.assert_allclose(obj_verts.min(axis=0), [-100.0, -50.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(obj_verts.max(axis=0), [100.0, 50.0, 300.0], atol=1e-4)

    # 4. export_mesh dispatcher + unsupported extension error
    dispatch_glb = tmp_path / "dispatch.glb"
    export_mesh(man, dispatch_glb)
    assert dispatch_glb.read_bytes()[:4] == b"glTF"

    with pytest.raises(ValueError, match="Unsupported"):
        export_mesh(man, tmp_path / "bad.ply")


def test_sdk_reference_contains_v2_apis() -> None:
    ref = get_sdk_reference()
    serialized = json.dumps(ref)
    for token in (
        "revolve",
        "extrude_polygon",
        "loft_sections",
        "stack_z",
        "fit_box",
        "sit_on",
        "align",
    ):
        assert token in serialized, f"Missing {token!r} in get_sdk_reference()"

    md = format_sdk_reference_markdown(ref)
    assert isinstance(md, str) and len(md) > 400
    for token in ("revolve", "extrude_polygon", "loft_sections", "stack_z", "fit_box"):
        assert token in md

    # Public package exports
    for attr in (
        "get_sdk_reference",
        "format_sdk_reference_markdown",
        "export_glb",
        "export_stl",
        "export_obj",
        "export_mesh",
        "run_benchmark",
    ):
        assert hasattr(koicad_sdf, attr), f"Missing top-level export koicad_sdf.{attr}"


def test_cli_build_doc_and_bench_smoke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. doc --format json
    rc = cli_main(["doc", "--format", "json"])
    assert rc == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert "profiles_2d_to_3d" in doc_payload

    # 2. doc --format markdown
    rc = cli_main(["doc", "--format", "markdown"])
    assert rc == 0
    assert "revolve" in capsys.readouterr().out

    # 3. build script outputting .glb and .stl (auto-bounded without --box)
    script_path = tmp_path / "vase.py"
    script_path.write_text(
        """
def build(sdf, m3d, params, box):
    return sdf.revolve([(24.0, 0.0), (36.0, 35.0), (20.0, 80.0)], smooth_profile=True)
""".strip()
        + "\n",
        encoding="utf-8",
    )

    glb_out = tmp_path / "vase.glb"
    rc = cli_main(["build", str(script_path), "--out", str(glb_out), "--res", "40"])
    assert rc == 0
    build_info = json.loads(capsys.readouterr().out)
    assert build_info["ok"] is True
    assert build_info["watertight"] is True
    assert build_info["num_tri"] > 0
    assert glb_out.is_file() and glb_out.read_bytes()[:4] == b"glTF"

    stl_out = tmp_path / "vase.stl"
    rc = cli_main(
        [
            "build",
            str(script_path),
            "--out",
            str(stl_out),
            "--box",
            "-45,-45,0,45,45,85",
            "--res",
            "40",
        ]
    )
    assert rc == 0
    _ = json.loads(capsys.readouterr().out)
    assert stl_out.is_file() and stl_out.stat().st_size > 84

    # 4. bench --res 48 --json
    rc = cli_main(["bench", "--res", "48", "--json"])
    assert rc == 0
    bench_payload = json.loads(capsys.readouterr().out)
    assert bench_payload["resolution"] == 48
    assert len(bench_payload["models"]) == 6
    assert bench_payload["summary"]["all_watertight"] is True


def test_docs_examples_and_vase_scripts_run_in_sandbox() -> None:
    from koicad_sdf.bench import V19_FLUTED_VASE_SCRIPT, V20_FLUTED_VASE_SCRIPT

    ref = get_sdk_reference()
    for name, script in ref["examples"].items():
        man = koicad_sdf.execute_sdf_script(script, {}, None, resolution=36)
        assert man.status() == m3d.Error.NoError and man.num_tri() > 0 and man.volume() > 0.0, (
            f"Doc example {name!r} failed"
        )

    vase_box = {
        "min": (-75.0, -75.0, 0.0),
        "max": (75.0, 75.0, 240.0),
        "size": (150.0, 150.0, 240.0),
        "center": (0.0, 0.0, 120.0),
    }
    man_v19 = koicad_sdf.execute_sdf_script(V19_FLUTED_VASE_SCRIPT, {}, vase_box, resolution=40)
    man_v20 = koicad_sdf.execute_sdf_script(V20_FLUTED_VASE_SCRIPT, {}, vase_box, resolution=40)
    assert man_v19.status() == m3d.Error.NoError and man_v19.volume() > 0.0
    assert man_v20.status() == m3d.Error.NoError and man_v20.volume() > 0.0

