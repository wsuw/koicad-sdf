"""Zero-dependency mesh exporters for ``koicad_sdf`` (binary GLB 2.0, binary STL, ASCII OBJ)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Sequence

import manifold3d as m3d
import numpy as np

from .mesh_engine import OrganicMeshError, manifold_to_arrays

__all__ = [
    "export_glb",
    "export_mesh",
    "export_obj",
    "export_stl",
]


def _validate_and_extract(manifold: m3d.Manifold) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(manifold, m3d.Manifold):
        raise OrganicMeshError(f"Expected manifold3d.Manifold, got {type(manifold).__name__}")
    if manifold.status() != m3d.Error.NoError or manifold.num_tri() == 0:
        raise OrganicMeshError(
            f"Cannot export invalid or empty Manifold (status={manifold.status()}, tris={manifold.num_tri()})"
        )
    verts, faces = manifold_to_arrays(manifold)
    if verts.shape[0] == 0 or faces.shape[0] == 0:
        raise OrganicMeshError("Cannot export empty mesh arrays")
    if not np.all(np.isfinite(verts)):
        raise OrganicMeshError("Cannot export mesh with non-finite vertices")
    return verts, faces


def _angle_weighted_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth angle-weighted unit vertex normals (V, 3) float64."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2

    fn = np.cross(e01, -e20)
    fn_len = np.linalg.norm(fn, axis=-1, keepdims=True)
    fn_unit = fn / np.maximum(fn_len, 1e-12)

    l01 = np.maximum(np.linalg.norm(e01, axis=-1), 1e-12)
    l12 = np.maximum(np.linalg.norm(e12, axis=-1), 1e-12)
    l20 = np.maximum(np.linalg.norm(e20, axis=-1), 1e-12)

    a0 = np.arccos(np.clip(np.sum(e01 * (-e20), axis=-1) / (l01 * l20), -1.0, 1.0))
    a1 = np.arccos(np.clip(np.sum(e12 * (-e01), axis=-1) / (l12 * l01), -1.0, 1.0))
    a2 = np.arccos(np.clip(np.sum(e20 * (-e12), axis=-1) / (l20 * l12), -1.0, 1.0))

    vnorm = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vnorm, faces[:, 0], fn_unit * a0[:, None])
    np.add.at(vnorm, faces[:, 1], fn_unit * a1[:, None])
    np.add.at(vnorm, faces[:, 2], fn_unit * a2[:, None])

    vn_len = np.linalg.norm(vnorm, axis=-1, keepdims=True)
    unit = vnorm / np.maximum(vn_len, 1e-12)
    # Fallback for any degenerate isolated vertex
    zero_mask = (vn_len[:, 0] <= 1e-12)
    if np.any(zero_mask):
        unit[zero_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return unit


def _pad4(data: bytes, pad_byte: bytes) -> bytes:
    rem = len(data) % 4
    if rem == 0:
        return data
    return data + pad_byte * (4 - rem)


def export_glb(
    manifold: m3d.Manifold,
    path: str | Path,
    *,
    convert_gltf_coords: bool = True,
    color_rgba: Sequence[float] = (0.82, 0.78, 0.73, 1.0),
) -> Path:
    """Write a valid binary glTF 2.0 (.glb) file with smooth vertex normals and PBR material.

    When ``convert_gltf_coords=True`` (default), converts native CAD ``(mm, +Z up)`` to
    glTF 2.0 ``(meters, +Y up)`` via ``(x, y, z)_mm -> (x/1000, z/1000, -y/1000)_m``.
    """
    verts, faces = _validate_and_extract(manifold)
    normals = _angle_weighted_normals(verts, faces)

    rgba = [float(c) for c in color_rgba]
    if len(rgba) != 4 or not all(np.isfinite(rgba)):
        raise ValueError(f"color_rgba must be a 4-tuple of finite floats, got {color_rgba!r}")

    if convert_gltf_coords:
        pos = np.empty((verts.shape[0], 3), dtype=np.float32)
        pos[:, 0] = (verts[:, 0] * 0.001).astype(np.float32)
        pos[:, 1] = (verts[:, 2] * 0.001).astype(np.float32)
        pos[:, 2] = (-verts[:, 1] * 0.001).astype(np.float32)

        nrm = np.empty((normals.shape[0], 3), dtype=np.float32)
        nrm[:, 0] = normals[:, 0].astype(np.float32)
        nrm[:, 1] = normals[:, 2].astype(np.float32)
        nrm[:, 2] = (-normals[:, 1]).astype(np.float32)
    else:
        pos = np.ascontiguousarray(verts, dtype=np.float32)
        nrm = np.ascontiguousarray(normals, dtype=np.float32)

    # Re-normalize float32 normals for strict glTF 2.0 unit-length compliance
    nrm_len = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(nrm_len > np.float32(1e-7), nrm / np.maximum(nrm_len, np.float32(1e-7)), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    nrm = np.ascontiguousarray(nrm, dtype=np.float32)

    indices = np.ascontiguousarray(faces.ravel(), dtype=np.uint32)

    pos_bytes = pos.astype("<f4", copy=False).tobytes()
    nrm_bytes = nrm.astype("<f4", copy=False).tobytes()
    idx_bytes = indices.astype("<u4", copy=False).tobytes()

    pos_offset = 0
    nrm_offset = len(pos_bytes)
    idx_offset = nrm_offset + len(nrm_bytes)
    bin_blob = _pad4(pos_bytes + nrm_bytes + idx_bytes, b"\x00")

    pos_min = [float(v) for v in pos.min(axis=0)]
    pos_max = [float(v) for v in pos.max(axis=0)]

    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "koicad-sdf",
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "koicad_sdf_mesh"}],
        "materials": [
            {
                "name": "koicad_sdf_default",
                "pbrMetallicRoughness": {
                    "baseColorFactor": rgba,
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.65,
                },
            }
        ],
        "meshes": [
            {
                "name": "koicad_sdf_mesh",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1},
                        "indices": 2,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": pos_offset,
                "byteLength": len(pos_bytes),
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": nrm_offset,
                "byteLength": len(nrm_bytes),
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": idx_offset,
                "byteLength": len(idx_bytes),
                "target": 34963,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(pos.shape[0]),
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(nrm.shape[0]),
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5125,
                "count": int(indices.size),
                "type": "SCALAR",
                "min": [int(indices.min())],
                "max": [int(indices.max())],
            },
        ],
    }

    json_bytes = _pad4(
        json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8"),
        b" ",
    )

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_length)
    json_header = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_header = struct.pack("<II", len(bin_blob), 0x004E4942)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + json_header + json_bytes + bin_header + bin_blob)
    return out_path


def export_stl(manifold: m3d.Manifold, path: str | Path) -> Path:
    """Write a valid binary STL file in native CAD coordinates (mm, +Z up)."""
    verts, faces = _validate_and_extract(manifold)
    tri_count = int(faces.shape[0])

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=-1, keepdims=True)
    fn_unit = np.where(fn_len > 1e-12, fn / np.maximum(fn_len, 1e-12), 0.0)

    stl_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    records = np.zeros(tri_count, dtype=stl_dtype)
    records["normal"] = fn_unit.astype(np.float32)
    records["v0"] = v0.astype(np.float32)
    records["v1"] = v1.astype(np.float32)
    records["v2"] = v2.astype(np.float32)
    records["attr"] = 0

    header = b"koicad-sdf binary STL (mm, +Z up)".ljust(80, b"\x00")[:80]
    count_bytes = struct.pack("<I", tri_count)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + count_bytes + records.tobytes())
    return out_path


def export_obj(manifold: m3d.Manifold, path: str | Path) -> Path:
    """Write a valid ASCII Wavefront OBJ file in native CAD coordinates (mm, +Z up)."""
    verts, faces = _validate_and_extract(manifold)
    normals = _angle_weighted_normals(verts, faces)

    lines: list[str] = ["# koicad-sdf OBJ (mm, +Z up)", "o koicad_sdf_mesh"]
    lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts)
    lines.extend(f"vn {nx:.6f} {ny:.6f} {nz:.6f}" for nx, ny, nz in normals)
    lines.extend(
        f"f {int(a) + 1}//{int(a) + 1} {int(b) + 1}//{int(b) + 1} {int(c) + 1}//{int(c) + 1}"
        for a, b, c in faces
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_mesh(
    manifold: m3d.Manifold,
    path: str | Path,
    *,
    convert_gltf_coords: bool = True,
    color_rgba: Sequence[float] = (0.82, 0.78, 0.73, 1.0),
) -> Path:
    """Dispatch mesh export by file extension (.glb, .stl, .obj)."""
    out_path = Path(path)
    ext = out_path.suffix.lower()
    if ext == ".glb":
        return export_glb(
            manifold,
            out_path,
            convert_gltf_coords=convert_gltf_coords,
            color_rgba=color_rgba,
        )
    if ext == ".stl":
        return export_stl(manifold, out_path)
    if ext == ".obj":
        return export_obj(manifold, out_path)
    raise ValueError(
        f"Unsupported mesh export format {ext!r} for {out_path}; supported extensions: .glb, .stl, .obj"
    )
