##########################
#CODE FOR 3D
##########################

#!/usr/bin/env python3
# baysor_infer_tile.py  (FIXED: correct box argument ordering)
from __future__ import annotations

import os, json, argparse, subprocess
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from skimage.draw import polygon as sk_polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# ----------------------------
# Geometry helpers
# ----------------------------
def load_tiles(tiles_json: str) -> List[Dict]:
    with open(tiles_json, "r") as f:
        obj = json.load(f)
    tiles = obj["tiles"] if "tiles" in obj else obj
    return tiles


def in_box(
    df: pd.DataFrame,
    x0, x1, y0, y1, z0, z1,
    x_col: str, y_col: str, z_col: str,
) -> np.ndarray:
    # half-open box: [min, max)
    x = df[x_col].to_numpy(np.float32, copy=False)
    y = df[y_col].to_numpy(np.float32, copy=False)
    z = df[z_col].to_numpy(np.float32, copy=False)
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & (z >= z0) & (z < z1)


def world_to_voxel_xyz(xw, yw, zw, *, halo_min_xyz, voxel_xy, voxel_z):
    x0, y0, z0 = halo_min_xyz
    xv = (xw - x0) / float(voxel_xy)
    yv = (yw - y0) / float(voxel_xy)
    zv = (zw - z0) / float(voxel_z)
    return xv.astype(np.float32), yv.astype(np.float32), zv.astype(np.float32)


def voxel_shape_from_box(halo_min_xyz, halo_max_xyz, voxel_xy, voxel_z) -> Tuple[int, int, int]:
    x0, y0, z0 = halo_min_xyz
    x1, y1, z1 = halo_max_xyz
    X = int(np.ceil((x1 - x0) / float(voxel_xy)))
    Y = int(np.ceil((y1 - y0) / float(voxel_xy)))
    Z = int(np.ceil((z1 - z0) / float(voxel_z)))
    return (max(Z, 1), max(Y, 4), max(X, 4))


# ----------------------------
# Baysor config + run
# ----------------------------
def write_baysor_config_toml(out_dir: str, *, force_2d: bool) -> str:
    cfg = f"""# Auto-generated Baysor config (tile)

[data]
x = "x"
y = "y"
z = "z"
gene = "gene"
force_2d = {"true" if force_2d else "false"}
min_molecules_per_gene = 1
exclude_genes = ""
min_molecules_per_cell = 3
min_molecules_per_segment = 0
confidence_nn_id = 1

[segmentation]
scale = 8
scale_std = "25%"
estimate_scale_from_centers = true
n_clusters = 4
prior_segmentation_confidence = 0.2
iters = 500
n_cells_init = 0
nuclei_genes = ""
cyto_genes = ""

[plotting]
gene_composition_neigborhood = 10
min_pixels_per_cell = 15
"""
    p = os.path.join(out_dir, "baysor_config.toml")
    with open(p, "w") as f:
        f.write(cfg)
    return p


def run_baysor(baysor_bin: str, cfg_path: str, molecules_csv: str, out_dir: str, extra: str = ""):
    os.makedirs(out_dir, exist_ok=True)
    cmd = [baysor_bin, "run"]
    if extra.strip():
        cmd += extra.strip().split()
    cmd += ["-p", molecules_csv, "-c", cfg_path, "-o", out_dir]
    print("[BAYSOR]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def find_polygons_json(baysor_out_dir: str) -> str:
    p3 = os.path.join(baysor_out_dir, "segmentation_polygons_3d.json")
    p2 = os.path.join(baysor_out_dir, "segmentation_polygons_2d.json")
    if os.path.exists(p3):
        return p3
    if os.path.exists(p2):
        return p2
    raise FileNotFoundError(f"No segmentation_polygons_*.json in {baysor_out_dir}")


# ----------------------------
# Rasterization + density
# ----------------------------
def rasterize_polygons_to_labels(
    polygons_json_path: str,
    *,
    shape_zyx: Tuple[int, int, int],
    min_area_px: float = 10.0,
    z_units: str = "index",   # "index" if JSON keys are z index; "um" otherwise
    z_step_um: float = 1.0,   # only if z_units="um"
) -> np.ndarray:
    with open(polygons_json_path, "r") as f:
        obj = json.load(f)

    Z, Y, X = shape_zyx
    labels = np.zeros((Z, Y, X), dtype=np.int32)

    # stable contiguous id map
    all_ids: List[str] = []
    for _, plane in obj.items():
        for feat in plane.get("features", []):
            if feat.get("id", None) is not None:
                all_ids.append(str(feat["id"]))
    all_ids = sorted(set(all_ids))
    id_map = {cid: i + 1 for i, cid in enumerate(all_ids)}

    def to_zi(zv: float) -> int:
        if z_units == "index":
            return int(round(float(zv)))
        return int(round(float(zv) / float(z_step_um)))

    for z_key, plane in obj.items():
        try:
            zi = to_zi(float(z_key))
        except Exception:
            continue
        if zi < 0 or zi >= Z:
            continue

        for feat in plane.get("features", []):
            cid = feat.get("id", None)
            if cid is None:
                continue
            lab = id_map[str(cid)]

            coords = (feat.get("geometry") or {}).get("coordinates", None)
            if coords is None or not isinstance(coords, list) or len(coords) == 0:
                continue
            outer = coords[0]
            if outer is None or len(outer) < 3:
                continue

            poly = np.asarray(outer, dtype=np.float32)
            if poly.ndim != 2 or poly.shape[1] != 2:
                continue

            x = poly[:, 0]
            y = poly[:, 1]

            area = 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
            if area < float(min_area_px):
                continue

            rr, cc = sk_polygon(y, x, shape=(Y, X))
            if rr.size:
                labels[zi, rr, cc] = int(lab)

    return labels.astype(np.int32)


def density_from_voxelized_points(xv, yv, zv, shape_zyx, sigma=(0.6, 1.0, 1.0)) -> np.ndarray:
    Z, Y, X = shape_zyx
    xi = np.clip(np.floor(xv).astype(np.int32), 0, X - 1)
    yi = np.clip(np.floor(yv).astype(np.int32), 0, Y - 1)
    zi = np.clip(np.floor(zv).astype(np.int32), 0, Z - 1)
    dens = np.zeros((Z, Y, X), np.float32)
    np.add.at(dens, (zi, yi, xi), 1.0)
    dens = ndi.gaussian_filter(dens, sigma=sigma).astype(np.float32)
    return dens


# ----------------------------
# PDFs (tile-local)
# ----------------------------
def write_debug_pdf(out_dir: str):
    pdf_path = os.path.join(out_dir, "debug_fg_aff_instances.pdf")
    pred = np.load(os.path.join(out_dir, "pred_instance_labels_zyx_halo.npy")).astype(np.int32)
    dens = np.load(os.path.join(out_dir, "dens_vol_zyx_halo.npy")).astype(np.float32)

    Z = pred.shape[0]
    dmax = float(dens.max())
    dens_disp = dens / (dmax + 1e-8) if dmax > 0 else dens

    with PdfPages(pdf_path) as pdf:
        for z in range(Z):
            ids = np.unique(pred[z])
            n_ids = int((ids > 0).sum())

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            axes[0].imshow(dens_disp[z], cmap="gray", vmin=0, vmax=1)
            axes[0].set_title(f"Density z={z}")
            axes[0].axis("off")

            axes[1].imshow(np.where(pred[z] > 0, pred[z] % 256, 0), cmap="tab20", interpolation="nearest")
            axes[1].set_title(f"Baysor instances (cells={n_ids})")
            axes[1].axis("off")

            fig.suptitle("Baysor Tile: Density / Instances", fontsize=14)
            fig.tight_layout(rect=[0, 0, 1, 0.92])
            pdf.savefig(fig)
            plt.close(fig)

    print("Wrote:", pdf_path)


def write_surface_pdf(out_dir: str, *, max_cells=2000, seed=0, alpha=0.7):
    out_pdf = os.path.join(out_dir, "pred_3d_surface.pdf")
    pred = np.load(os.path.join(out_dir, "pred_instance_labels_zyx_halo.npy")).astype(np.int32)
    Z, Y, X = pred.shape
    ids = np.unique(pred)
    ids = ids[ids > 0].astype(np.int32)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    if ids.size == 0:
        ax.set_title("No instances", fontsize=14)
    else:
        rng = np.random.default_rng(int(seed))
        if ids.size > int(max_cells):
            ids = np.sort(rng.choice(ids, size=int(max_cells), replace=False))

        objs = ndi.find_objects(pred)
        drawn = 0
        for cid in ids.tolist():
            if cid <= 0 or cid > len(objs) or objs[cid - 1] is None:
                continue
            sl = objs[cid - 1]
            z0, z1 = sl[0].start, sl[0].stop
            y0, y1 = sl[1].start, sl[1].stop
            x0, x1 = sl[2].start, sl[2].stop

            z0 = max(0, z0 - 1); z1 = min(Z, z1 + 1)
            y0 = max(0, y0 - 1); y1 = min(Y, y1 + 1)
            x0 = max(0, x0 - 1); x1 = min(X, x1 + 1)

            crop = (pred[z0:z1, y0:y1, x0:x1] == cid).astype(np.uint8)
            if crop.sum() < 10:
                continue
            try:
                verts, faces, _, _ = marching_cubes(crop, level=0.5)
            except Exception:
                continue

            verts[:, 0] += z0
            verts[:, 1] += y0
            verts[:, 2] += x0
            tris = verts[faces][:, :, [2, 1, 0]]

            mesh = Poly3DCollection(tris, alpha=float(alpha))
            c_rng = np.random.default_rng(int(seed) + 1000003 * int(cid))
            mesh.set_facecolor(tuple(c_rng.uniform(0.2, 0.9, size=3)))
            mesh.set_edgecolor("none")
            ax.add_collection3d(mesh)
            drawn += 1

        ax.set_title(f"Baysor 3D surfaces (showing {drawn})", fontsize=14)

    ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.set_zlim(0, Z)
    ax.set_xlabel("X (vox)"); ax.set_ylabel("Y (vox)"); ax.set_zlabel("Z (vox)")
    ax.set_box_aspect((X, Y, max(Z, 1)))
    ax.view_init(elev=20, azim=-45)

    plt.tight_layout()
    plt.savefig(out_pdf, dpi=150)
    plt.close(fig)
    print("Wrote:", out_pdf)


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--tiles_json", required=True)
    ap.add_argument("--tile_id", type=int, required=True)
    ap.add_argument("--out_root", required=True)

    ap.add_argument("--x_col", default="global_x")
    ap.add_argument("--y_col", default="global_y")
    ap.add_argument("--z_col", default="global_z")
    ap.add_argument("--gene_col", default="gene")
    ap.add_argument("--skip_blank", action="store_true"); ap.set_defaults(skip_blank=True)

    ap.add_argument("--voxel_xy", type=float, default=1.0)
    ap.add_argument("--voxel_z", type=float, default=1.0)

    ap.add_argument("--baysor_bin", required=True)
    ap.add_argument("--baysor_extra", default="")
    ap.add_argument("--force_2d", action="store_true"); ap.set_defaults(force_2d=False)

    ap.add_argument("--min_halo_transcripts", type=int, default=500)
    ap.add_argument("--min_poly_area_px", type=float, default=10.0)

    ap.add_argument("--surface_max_cells", type=int, default=2000)
    ap.add_argument("--surface_alpha", type=float, default=0.7)

    # optional memory/speed knobs for CSV reading
    ap.add_argument("--csv_chunksize", type=int, default=2_000_000)
    ap.add_argument("--dtype_float", type=str, default="float32")  # float32 is fine

    args = ap.parse_args()

    tiles = load_tiles(args.tiles_json)
    t = None
    for x in tiles:
        if int(x["tile_id"]) == int(args.tile_id):
            t = x
            break
    if t is None:
        raise ValueError(f"tile_id {args.tile_id} not found in tiles.json")

    # World boxes
    halo_min = tuple(map(float, t["halo_min_xyz"]))
    halo_max = tuple(map(float, t["halo_max_xyz"]))
    core_min = tuple(map(float, t["core_min_xyz"]))
    core_max = tuple(map(float, t["core_max_xyz"]))

    out_dir = os.path.join(args.out_root, f"tile_{int(args.tile_id):06d}")
    os.makedirs(out_dir, exist_ok=True)

    # Stream CSV in chunks (safer for big files)
    usecols = [args.x_col, args.y_col, args.z_col, args.gene_col]
    dtypes = {
        args.x_col: args.dtype_float,
        args.y_col: args.dtype_float,
        args.z_col: args.dtype_float,
        args.gene_col: "category",
    }

    parts = []
    for chunk in pd.read_csv(args.in_csv, usecols=usecols, dtype=dtypes, chunksize=int(args.csv_chunksize)):
        if len(chunk) == 0:
            continue
        if args.skip_blank:
            chunk = chunk[~chunk[args.gene_col].astype(str).str.startswith("Blank", na=False)]
            if len(chunk) == 0:
                continue

        # ---- FIXED ORDER HERE ----
        mh = in_box(
            chunk,
            halo_min[0], halo_max[0],
            halo_min[1], halo_max[1],
            halo_min[2], halo_max[2],
            args.x_col, args.y_col, args.z_col
        )
        if np.any(mh):
            parts.append(chunk.loc[mh].copy())

    if not parts:
        halo_df = pd.DataFrame(columns=usecols)
    else:
        halo_df = pd.concat(parts, ignore_index=True)

    n_halo = int(len(halo_df))
    if n_halo < int(args.min_halo_transcripts):
        meta = {
            "tile_id": int(args.tile_id),
            "halo_min_xyz": list(map(float, halo_min)),
            "halo_max_xyz": list(map(float, halo_max)),
            "core_min_xyz": list(map(float, core_min)),
            "core_max_xyz": list(map(float, core_max)),
            "voxel_xy": float(args.voxel_xy),
            "voxel_z": float(args.voxel_z),
            "skipped": True,
            "reason": f"n_halo_transcripts={n_halo} < min_halo_transcripts={int(args.min_halo_transcripts)}",
        }
        with open(os.path.join(out_dir, "tile_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(meta["reason"], flush=True)
        return

    # Voxel coords inside halo (tile-local)
    xv, yv, zv = world_to_voxel_xyz(
        halo_df[args.x_col].to_numpy(np.float32, copy=False),
        halo_df[args.y_col].to_numpy(np.float32, copy=False),
        halo_df[args.z_col].to_numpy(np.float32, copy=False),
        halo_min_xyz=halo_min,
        voxel_xy=float(args.voxel_xy),
        voxel_z=float(args.voxel_z),
    )

    # Baysor input: voxel coords (px)
    mol_csv = os.path.join(out_dir, "baysor_molecules.csv")
    pd.DataFrame({
        "x": xv,
        "y": yv,
        "z": zv,
        "gene": halo_df[args.gene_col].astype(str).to_numpy(),
    }).to_csv(mol_csv, index=False)

    cfg = write_baysor_config_toml(out_dir, force_2d=bool(args.force_2d))
    baysor_out = os.path.join(out_dir, "baysor")
    run_baysor(args.baysor_bin, cfg, mol_csv, baysor_out, extra=args.baysor_extra)

    poly = find_polygons_json(baysor_out)

    shape_zyx = voxel_shape_from_box(halo_min, halo_max, float(args.voxel_xy), float(args.voxel_z))
    labels = rasterize_polygons_to_labels(
        poly,
        shape_zyx=shape_zyx,
        min_area_px=float(args.min_poly_area_px),
        z_units="index",
        z_step_um=1.0,
    )

    dens = density_from_voxelized_points(xv, yv, zv, shape_zyx, sigma=(0.6, 1.0, 1.0))

    np.save(os.path.join(out_dir, "pred_instance_labels_zyx_halo.npy"), labels.astype(np.int32))
    np.save(os.path.join(out_dir, "dens_vol_zyx_halo.npy"), dens.astype(np.float32))

    # ---- FIXED ORDER HERE (CORE MASK) ----
    mc = in_box(
        halo_df,
        core_min[0], core_max[0],
        core_min[1], core_max[1],
        core_min[2], core_max[2],
        args.x_col, args.y_col, args.z_col
    )
    core_df = halo_df.loc[mc].copy()

    if len(core_df) > 0:
        xv_c, yv_c, zv_c = world_to_voxel_xyz(
            core_df[args.x_col].to_numpy(np.float32, copy=False),
            core_df[args.y_col].to_numpy(np.float32, copy=False),
            core_df[args.z_col].to_numpy(np.float32, copy=False),
            halo_min_xyz=halo_min,
            voxel_xy=float(args.voxel_xy),
            voxel_z=float(args.voxel_z),
        )
        Z, Y, X = shape_zyx
        xi = np.clip(np.floor(xv_c).astype(np.int32), 0, X - 1)
        yi = np.clip(np.floor(yv_c).astype(np.int32), 0, Y - 1)
        zi = np.clip(np.floor(zv_c).astype(np.int32), 0, Z - 1)
        tile_local = labels[zi, yi, xi].astype(np.int32)

        out_assign = pd.DataFrame({
            "x": core_df[args.x_col].to_numpy(np.float32, copy=False),
            "y": core_df[args.y_col].to_numpy(np.float32, copy=False),
            "z": core_df[args.z_col].to_numpy(np.float32, copy=False),
            "gene": core_df[args.gene_col].astype(str).to_numpy(),
            "tile_id": np.int32(args.tile_id),
            "tile_local_cell": tile_local,
        })
    else:
        out_assign = pd.DataFrame(columns=["x", "y", "z", "gene", "tile_id", "tile_local_cell"])

    out_assign.to_parquet(os.path.join(out_dir, "transcript_assignments_core.parquet"), index=False)

    meta = {
        "tile_id": int(args.tile_id),
        "halo_min_xyz": list(map(float, halo_min)),
        "halo_max_xyz": list(map(float, halo_max)),
        "core_min_xyz": list(map(float, core_min)),
        "core_max_xyz": list(map(float, core_max)),
        "voxel_xy": float(args.voxel_xy),
        "voxel_z": float(args.voxel_z),
        "shape_zyx": [int(shape_zyx[0]), int(shape_zyx[1]), int(shape_zyx[2])],
        "skipped": False,
        "n_halo_transcripts": int(n_halo),
        "n_core_transcripts": int(len(core_df)),
    }
    with open(os.path.join(out_dir, "tile_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # PDFs
    write_debug_pdf(out_dir)
    write_surface_pdf(out_dir, max_cells=int(args.surface_max_cells), seed=0, alpha=float(args.surface_alpha))

    print("[DONE] tile", args.tile_id, "out=", out_dir, flush=True)


if __name__ == "__main__":
    main()


















# ###########################
# # UPDATED CODE NEEDED FOR 2D
# ###########################

# #!/usr/bin/env python3
# from __future__ import annotations

# import os
# import json
# import argparse
# import subprocess
# import traceback
# from typing import Dict, Tuple, List

# import numpy as np
# import pandas as pd

# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# from matplotlib.backends.backend_pdf import PdfPages

# from scipy import ndimage as ndi
# from skimage.measure import marching_cubes
# from skimage.draw import polygon as sk_polygon
# from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# # ----------------------------
# # Geometry helpers
# # ----------------------------
# def load_tiles(tiles_json: str) -> List[Dict]:
#     with open(tiles_json, "r") as f:
#         obj = json.load(f)
#     tiles = obj["tiles"] if "tiles" in obj else obj
#     return tiles


# def in_box(
#     df: pd.DataFrame,
#     x0, x1, y0, y1, z0, z1,
#     x_col: str, y_col: str, z_col: str,
#     *,
#     force_2d: bool = False,
# ) -> np.ndarray:
#     """
#     Half-open box: [min, max)

#     For true 2D data, z filtering can accidentally remove everything when
#     z is constant and core_min_z == core_max_z. In that case, ignore z.
#     """
#     x = df[x_col].to_numpy(np.float32, copy=False)
#     y = df[y_col].to_numpy(np.float32, copy=False)
#     z = df[z_col].to_numpy(np.float32, copy=False)

#     xy_mask = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)

#     if force_2d:
#         return xy_mask

#     if len(z) > 0 and np.allclose(z, z[0], atol=1e-6):
#         return xy_mask

#     return xy_mask & (z >= z0) & (z < z1)


# def world_to_voxel_xyz(xw, yw, zw, *, halo_min_xyz, voxel_xy, voxel_z):
#     x0, y0, z0 = halo_min_xyz
#     xv = (xw - x0) / float(voxel_xy)
#     yv = (yw - y0) / float(voxel_xy)
#     zv = (zw - z0) / float(voxel_z)
#     return xv.astype(np.float32), yv.astype(np.float32), zv.astype(np.float32)


# def voxel_shape_from_box(halo_min_xyz, halo_max_xyz, voxel_xy, voxel_z) -> Tuple[int, int, int]:
#     x0, y0, z0 = halo_min_xyz
#     x1, y1, z1 = halo_max_xyz
#     X = int(np.ceil((x1 - x0) / float(voxel_xy)))
#     Y = int(np.ceil((y1 - y0) / float(voxel_xy)))
#     Z = int(np.ceil((z1 - z0) / float(voxel_z)))
#     return (max(Z, 1), max(Y, 4), max(X, 4))


# # ----------------------------
# # Baysor config + run
# # ----------------------------
# def write_baysor_config_toml(out_dir: str, *, force_2d: bool) -> str:
#     cfg = f"""# Auto-generated Baysor config (tile)

# [data]
# x = "x"
# y = "y"
# z = "z"
# gene = "gene"
# force_2d = {"true" if force_2d else "false"}
# min_molecules_per_gene = 1
# exclude_genes = ""
# min_molecules_per_cell = 3
# min_molecules_per_segment = 0
# confidence_nn_id = 1

# [segmentation]
# scale = 8
# scale_std = "25%"
# estimate_scale_from_centers = true
# n_clusters = 4
# prior_segmentation_confidence = 0.2
# iters = 500
# n_cells_init = 0
# nuclei_genes = ""
# cyto_genes = ""

# [plotting]
# gene_composition_neigborhood = 10
# min_pixels_per_cell = 15
# """
#     p = os.path.join(out_dir, "baysor_config.toml")
#     with open(p, "w") as f:
#         f.write(cfg)
#     return p


# def run_baysor(baysor_bin: str, cfg_path: str, molecules_csv: str, out_dir: str, extra: str = ""):
#     os.makedirs(out_dir, exist_ok=True)
#     cmd = [baysor_bin, "run"]
#     if extra.strip():
#         cmd += extra.strip().split()
#     cmd += ["-p", molecules_csv, "-c", cfg_path, "-o", out_dir]
#     print("[BAYSOR]", " ".join(cmd), flush=True)
#     subprocess.run(cmd, check=True)


# def find_polygons_json(baysor_out_dir: str) -> str:
#     p3 = os.path.join(baysor_out_dir, "segmentation_polygons_3d.json")
#     p2 = os.path.join(baysor_out_dir, "segmentation_polygons_2d.json")
#     if os.path.exists(p3):
#         return p3
#     if os.path.exists(p2):
#         return p2
#     raise FileNotFoundError(f"No segmentation_polygons_*.json in {baysor_out_dir}")


# # ----------------------------
# # Rasterization + density
# # ----------------------------
# def rasterize_polygons_to_labels(
#     polygons_json_path: str,
#     *,
#     shape_zyx: Tuple[int, int, int],
#     halo_min_xyz: Tuple[float, float, float],
#     voxel_z: float,
#     min_area_px: float = 10.0,
#     z_units: str = "index",
#     z_step_um: float = 1.0,
#     force_2d: bool = False,
# ) -> np.ndarray:
#     with open(polygons_json_path, "r") as f:
#         obj = json.load(f)

#     Z, Y, X = shape_zyx
#     labels = np.zeros((Z, Y, X), dtype=np.int32)

#     _, _, z0 = map(float, halo_min_xyz)
#     default_zi = int(np.floor((0.0 - z0) / float(voxel_z)))
#     default_zi = max(0, min(Z - 1, default_zi))

#     def to_zi(zv) -> int:
#         if force_2d:
#             return default_zi
#         if zv is None:
#             return default_zi
#         try:
#             if z_units == "index":
#                 zi = int(round(float(zv)))
#             else:
#                 zi = int(round(float(zv) / float(z_step_um)))
#         except Exception:
#             return default_zi
#         return max(0, min(Z - 1, zi))

#     def extract_planes_and_features(obj):
#         """
#         Returns list of (z_key, features_list)
#         Supports:
#           1) {"0": {"features":[...]}, "1": {"features":[...]}}
#           2) {"0": [...], "1": [...]}
#           3) {"features":[...]}
#           4) [...]
#         """
#         out = []

#         if isinstance(obj, dict):
#             # GeoJSON FeatureCollection
#             if "features" in obj and isinstance(obj["features"], list):
#                 out.append((None, obj["features"]))
#                 return out

#             # dict of planes
#             for z_key, plane in obj.items():
#                 if isinstance(plane, dict):
#                     feats = plane.get("features", [])
#                     if isinstance(feats, list):
#                         out.append((z_key, feats))
#                 elif isinstance(plane, list):
#                     out.append((z_key, plane))
#             return out

#         # top-level list
#         if isinstance(obj, list):
#             out.append((None, obj))
#             return out

#         return out

#     planes = extract_planes_and_features(obj)

#     if not planes:
#         print("[RASTER] no valid polygon features found", flush=True)
#         return labels.astype(np.int32)

#     # stable contiguous id map
#     all_ids: List[str] = []
#     for _, feats in planes:
#         for feat in feats:
#             if isinstance(feat, dict) and feat.get("id", None) is not None:
#                 all_ids.append(str(feat["id"]))
#     all_ids = sorted(set(all_ids))
#     id_map = {cid: i + 1 for i, cid in enumerate(all_ids)}

#     polygons_drawn = 0

#     for z_key, feats in planes:
#         zi_from_key = to_zi(z_key)

#         for feat in feats:
#             if not isinstance(feat, dict):
#                 continue

#             cid = feat.get("id", None)
#             if cid is None:
#                 continue
#             lab = id_map[str(cid)]

#             geom = feat.get("geometry") or {}
#             coords = geom.get("coordinates", None)
#             if coords is None or not isinstance(coords, list) or len(coords) == 0:
#                 continue

#             outer = coords[0]
#             if outer is None or len(outer) < 3:
#                 continue

#             poly = np.asarray(outer, dtype=np.float32)
#             if poly.ndim != 2 or poly.shape[1] < 2:
#                 continue

#             if poly.shape[1] >= 3 and not force_2d:
#                 zi = to_zi(float(np.median(poly[:, 2])))
#             else:
#                 zi = zi_from_key

#             x = poly[:, 0]
#             y = poly[:, 1]

#             area = 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
#             if area < float(min_area_px):
#                 continue

#             rr, cc = sk_polygon(y, x, shape=(Y, X))
#             if rr.size:
#                 labels[zi, rr, cc] = int(lab)
#                 polygons_drawn += 1

#     print(
#         f"[RASTER] planes={len(planes)} polygons_drawn={polygons_drawn} "
#         f"labels_max={int(labels.max())} default_zi_for_2D={default_zi}",
#         flush=True,
#     )
#     return labels.astype(np.int32)


# def density_from_voxelized_points(xv, yv, zv, shape_zyx, sigma=(0.6, 1.0, 1.0)) -> np.ndarray:
#     Z, Y, X = shape_zyx
#     xi = np.clip(np.floor(xv).astype(np.int32), 0, X - 1)
#     yi = np.clip(np.floor(yv).astype(np.int32), 0, Y - 1)
#     zi = np.clip(np.floor(zv).astype(np.int32), 0, Z - 1)
#     dens = np.zeros((Z, Y, X), np.float32)
#     np.add.at(dens, (zi, yi, xi), 1.0)
#     dens = ndi.gaussian_filter(dens, sigma=sigma).astype(np.float32)
#     return dens


# # ----------------------------
# # PDFs (tile-local)
# # ----------------------------
# def write_debug_pdf(out_dir: str):
#     pdf_path = os.path.join(out_dir, "debug_fg_aff_instances.pdf")
#     pred = np.load(os.path.join(out_dir, "pred_instance_labels_zyx_halo.npy")).astype(np.int32)
#     dens = np.load(os.path.join(out_dir, "dens_vol_zyx_halo.npy")).astype(np.float32)

#     Z = pred.shape[0]
#     dmax = float(dens.max())
#     dens_disp = dens / (dmax + 1e-8) if dmax > 0 else dens

#     with PdfPages(pdf_path) as pdf:
#         for z in range(Z):
#             ids = np.unique(pred[z])
#             n_ids = int((ids > 0).sum())

#             fig, axes = plt.subplots(1, 2, figsize=(12, 5))
#             axes[0].imshow(dens_disp[z], cmap="gray", vmin=0, vmax=1)
#             axes[0].set_title(f"Density z={z}")
#             axes[0].axis("off")

#             axes[1].imshow(np.where(pred[z] > 0, pred[z] % 256, 0), cmap="tab20", interpolation="nearest")
#             axes[1].set_title(f"Baysor instances (cells={n_ids})")
#             axes[1].axis("off")

#             fig.suptitle("Baysor Tile: Density / Instances", fontsize=14)
#             fig.tight_layout(rect=[0, 0, 1, 0.92])
#             pdf.savefig(fig)
#             plt.close(fig)

#     print("Wrote:", pdf_path)


# def write_surface_pdf(out_dir: str, *, max_cells=2000, seed=0, alpha=0.7):
#     out_pdf = os.path.join(out_dir, "pred_3d_surface.pdf")
#     pred = np.load(os.path.join(out_dir, "pred_instance_labels_zyx_halo.npy")).astype(np.int32)
#     Z, Y, X = pred.shape
#     ids = np.unique(pred)
#     ids = ids[ids > 0].astype(np.int32)

#     fig = plt.figure(figsize=(10, 8))
#     ax = fig.add_subplot(111, projection="3d")

#     if ids.size == 0:
#         ax.set_title("No instances", fontsize=14)
#     else:
#         rng = np.random.default_rng(int(seed))
#         if ids.size > int(max_cells):
#             ids = np.sort(rng.choice(ids, size=int(max_cells), replace=False))

#         objs = ndi.find_objects(pred)
#         drawn = 0
#         for cid in ids.tolist():
#             if cid <= 0 or cid > len(objs) or objs[cid - 1] is None:
#                 continue
#             sl = objs[cid - 1]
#             z0, z1 = sl[0].start, sl[0].stop
#             y0, y1 = sl[1].start, sl[1].stop
#             x0, x1 = sl[2].start, sl[2].stop

#             z0 = max(0, z0 - 1)
#             z1 = min(Z, z1 + 1)
#             y0 = max(0, y0 - 1)
#             y1 = min(Y, y1 + 1)
#             x0 = max(0, x0 - 1)
#             x1 = min(X, x1 + 1)

#             crop = (pred[z0:z1, y0:y1, x0:x1] == cid).astype(np.uint8)
#             if crop.sum() < 10:
#                 continue
#             try:
#                 verts, faces, _, _ = marching_cubes(crop, level=0.5)
#             except Exception:
#                 continue

#             verts[:, 0] += z0
#             verts[:, 1] += y0
#             verts[:, 2] += x0
#             tris = verts[faces][:, :, [2, 1, 0]]

#             mesh = Poly3DCollection(tris, alpha=float(alpha))
#             c_rng = np.random.default_rng(int(seed) + 1000003 * int(cid))
#             mesh.set_facecolor(tuple(c_rng.uniform(0.2, 0.9, size=3)))
#             mesh.set_edgecolor("none")
#             ax.add_collection3d(mesh)
#             drawn += 1

#         ax.set_title(f"Baysor 3D surfaces (showing {drawn})", fontsize=14)

#     ax.set_xlim(0, X)
#     ax.set_ylim(0, Y)
#     ax.set_zlim(0, Z)
#     ax.set_xlabel("X (vox)")
#     ax.set_ylabel("Y (vox)")
#     ax.set_zlabel("Z (vox)")
#     ax.set_box_aspect((X, Y, max(Z, 1)))
#     ax.view_init(elev=20, azim=-45)

#     plt.tight_layout()
#     plt.savefig(out_pdf, dpi=150)
#     plt.close(fig)
#     print("Wrote:", out_pdf)


# # ----------------------------
# # Main
# # ----------------------------
# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--in_csv", required=True)
#     ap.add_argument("--tiles_json", required=True)
#     ap.add_argument("--tile_id", type=int, required=True)
#     ap.add_argument("--out_root", required=True)

#     ap.add_argument("--x_col", default="global_x")
#     ap.add_argument("--y_col", default="global_y")
#     ap.add_argument("--z_col", default="global_z")
#     ap.add_argument("--gene_col", default="gene")
#     ap.add_argument("--skip_blank", action="store_true")
#     ap.set_defaults(skip_blank=True)

#     ap.add_argument("--voxel_xy", type=float, default=1.0)
#     ap.add_argument("--voxel_z", type=float, default=1.0)

#     ap.add_argument("--baysor_bin", required=True)
#     ap.add_argument("--baysor_extra", default="")
#     ap.add_argument("--force_2d", action="store_true")
#     ap.set_defaults(force_2d=True)

#     ap.add_argument("--min_halo_transcripts", type=int, default=500)
#     ap.add_argument("--min_poly_area_px", type=float, default=10.0)

#     ap.add_argument("--surface_max_cells", type=int, default=2000)
#     ap.add_argument("--surface_alpha", type=float, default=0.7)

#     ap.add_argument("--csv_chunksize", type=int, default=2_000_000)
#     ap.add_argument("--dtype_float", type=str, default="float32")

#     args = ap.parse_args()

#     tiles = load_tiles(args.tiles_json)
#     t = None
#     for x in tiles:
#         if int(x["tile_id"]) == int(args.tile_id):
#             t = x
#             break
#     if t is None:
#         raise ValueError(f"tile_id {args.tile_id} not found in tiles.json")

#     halo_min = tuple(map(float, t["halo_min_xyz"]))
#     halo_max = tuple(map(float, t["halo_max_xyz"]))
#     core_min = tuple(map(float, t["core_min_xyz"]))
#     core_max = tuple(map(float, t["core_max_xyz"]))

#     out_dir = os.path.join(args.out_root, f"tile_{int(args.tile_id):06d}")
#     os.makedirs(out_dir, exist_ok=True)

#     usecols = [args.x_col, args.y_col, args.z_col, args.gene_col]
#     dtypes = {
#         args.x_col: args.dtype_float,
#         args.y_col: args.dtype_float,
#         args.z_col: args.dtype_float,
#         args.gene_col: "category",
#     }

#     parts = []
#     for chunk in pd.read_csv(args.in_csv, usecols=usecols, dtype=dtypes, chunksize=int(args.csv_chunksize)):
#         if len(chunk) == 0:
#             continue
#         if args.skip_blank:
#             chunk = chunk[~chunk[args.gene_col].astype(str).str.startswith("Blank", na=False)]
#             if len(chunk) == 0:
#                 continue

#         mh = in_box(
#             chunk,
#             halo_min[0], halo_max[0],
#             halo_min[1], halo_max[1],
#             halo_min[2], halo_max[2],
#             args.x_col, args.y_col, args.z_col,
#             force_2d=bool(args.force_2d),
#         )
#         if np.any(mh):
#             parts.append(chunk.loc[mh].copy())

#     if not parts:
#         halo_df = pd.DataFrame(columns=usecols)
#     else:
#         halo_df = pd.concat(parts, ignore_index=True)

#     n_halo = int(len(halo_df))
#     if n_halo < int(args.min_halo_transcripts):
#         meta = {
#             "tile_id": int(args.tile_id),
#             "halo_min_xyz": list(map(float, halo_min)),
#             "halo_max_xyz": list(map(float, halo_max)),
#             "core_min_xyz": list(map(float, core_min)),
#             "core_max_xyz": list(map(float, core_max)),
#             "voxel_xy": float(args.voxel_xy),
#             "voxel_z": float(args.voxel_z),
#             "skipped": True,
#             "reason": f"n_halo_transcripts={n_halo} < min_halo_transcripts={int(args.min_halo_transcripts)}",
#         }
#         with open(os.path.join(out_dir, "tile_meta.json"), "w") as f:
#             json.dump(meta, f, indent=2)
#         print(meta["reason"], flush=True)
#         return

#     xv, yv, zv = world_to_voxel_xyz(
#         halo_df[args.x_col].to_numpy(np.float32, copy=False),
#         halo_df[args.y_col].to_numpy(np.float32, copy=False),
#         halo_df[args.z_col].to_numpy(np.float32, copy=False),
#         halo_min_xyz=halo_min,
#         voxel_xy=float(args.voxel_xy),
#         voxel_z=float(args.voxel_z),
#     )

#     mol_csv = os.path.join(out_dir, "baysor_molecules.csv")
#     pd.DataFrame({
#         "x": xv,
#         "y": yv,
#         "z": zv,
#         "gene": halo_df[args.gene_col].astype(str).to_numpy(),
#     }).to_csv(mol_csv, index=False)

#     cfg = write_baysor_config_toml(out_dir, force_2d=bool(args.force_2d))
#     baysor_out = os.path.join(out_dir, "baysor")
#     run_baysor(args.baysor_bin, cfg, mol_csv, baysor_out, extra=args.baysor_extra)

#     try:
#         print(f"[DEBUG] Baysor finished for tile {args.tile_id}", flush=True)
#         print(f"[DEBUG] baysor_out exists: {os.path.isdir(baysor_out)}", flush=True)
#         print(f"[DEBUG] baysor_out files: {sorted(os.listdir(baysor_out))}", flush=True)

#         poly = find_polygons_json(baysor_out)
#         print(f"[DEBUG] polygon file found: {poly}", flush=True)

#         shape_zyx = voxel_shape_from_box(halo_min, halo_max, float(args.voxel_xy), float(args.voxel_z))
#         print(f"[DEBUG] shape_zyx = {shape_zyx}", flush=True)

#         labels = rasterize_polygons_to_labels(
#             poly,
#             shape_zyx=shape_zyx,
#             halo_min_xyz=halo_min,
#             voxel_z=float(args.voxel_z),
#             min_area_px=float(args.min_poly_area_px),
#             z_units="index",
#             z_step_um=1.0,
#             force_2d=bool(args.force_2d),
#         )
#         print(f"[DEBUG] labels.max() = {int(labels.max())}", flush=True)

#         dens = density_from_voxelized_points(xv, yv, zv, shape_zyx, sigma=(0.6, 1.0, 1.0))
#         print("[DEBUG] density computed", flush=True)

#         np.save(os.path.join(out_dir, "pred_instance_labels_zyx_halo.npy"), labels.astype(np.int32))
#         np.save(os.path.join(out_dir, "dens_vol_zyx_halo.npy"), dens.astype(np.float32))
#         print("[DEBUG] saved npy outputs", flush=True)

#         mc = in_box(
#             halo_df,
#             core_min[0], core_max[0],
#             core_min[1], core_max[1],
#             core_min[2], core_max[2],
#             args.x_col, args.y_col, args.z_col,
#             force_2d=bool(args.force_2d),
#         )
#         core_df = halo_df.loc[mc].copy()

#         print(f"[DEBUG] n_halo_transcripts={len(halo_df)}", flush=True)
#         print(f"[DEBUG] n_core_transcripts={len(core_df)}", flush=True)

#         if len(core_df) > 0:
#             xv_c, yv_c, zv_c = world_to_voxel_xyz(
#                 core_df[args.x_col].to_numpy(np.float32, copy=False),
#                 core_df[args.y_col].to_numpy(np.float32, copy=False),
#                 core_df[args.z_col].to_numpy(np.float32, copy=False),
#                 halo_min_xyz=halo_min,
#                 voxel_xy=float(args.voxel_xy),
#                 voxel_z=float(args.voxel_z),
#             )
#             Z, Y, X = shape_zyx
#             xi = np.clip(np.floor(xv_c).astype(np.int32), 0, X - 1)
#             yi = np.clip(np.floor(yv_c).astype(np.int32), 0, Y - 1)
#             zi = np.clip(np.floor(zv_c).astype(np.int32), 0, Z - 1)
#             tile_local = labels[zi, yi, xi].astype(np.int32)

#             print("\n[DEBUG] frac tile_local > 0:", float((tile_local > 0).mean()), flush=True)
#             print("[DEBUG] unique tile_local > 0:", int(np.unique(tile_local[tile_local > 0]).size), flush=True)
#             print("[DEBUG] tile_local value_counts head:", pd.Series(tile_local).value_counts().head(20), flush=True)

#             out_assign = pd.DataFrame({
#                 "x": core_df[args.x_col].to_numpy(np.float32, copy=False),
#                 "y": core_df[args.y_col].to_numpy(np.float32, copy=False),
#                 "z": core_df[args.z_col].to_numpy(np.float32, copy=False),
#                 "gene": core_df[args.gene_col].astype(str).to_numpy(),
#                 "tile_id": np.int32(args.tile_id),
#                 "tile_local_cell": tile_local,
#             })
#         else:
#             out_assign = pd.DataFrame(columns=["x", "y", "z", "gene", "tile_id", "tile_local_cell"])

#         out_assign.to_parquet(os.path.join(out_dir, "transcript_assignments_core.parquet"), index=False)
#         print("[DEBUG] wrote transcript_assignments_core.parquet", flush=True)

#         uniq = np.unique(labels)
#         n_cells_raster = int(np.sum(uniq > 0))
#         frac_core_assigned = float((out_assign["tile_local_cell"] > 0).mean()) if len(out_assign) else 0.0
#         n_unique_core_cells = int(out_assign.loc[out_assign["tile_local_cell"] > 0, "tile_local_cell"].nunique()) if len(out_assign) else 0

#         meta = {
#             "tile_id": int(args.tile_id),
#             "halo_min_xyz": list(map(float, halo_min)),
#             "halo_max_xyz": list(map(float, halo_max)),
#             "core_min_xyz": list(map(float, core_min)),
#             "core_max_xyz": list(map(float, core_max)),
#             "voxel_xy": float(args.voxel_xy),
#             "voxel_z": float(args.voxel_z),
#             "shape_zyx": [int(shape_zyx[0]), int(shape_zyx[1]), int(shape_zyx[2])],
#             "skipped": False,
#             "n_halo_transcripts": int(n_halo),
#             "n_core_transcripts": int(len(core_df)),
#             "labels_max": int(labels.max()),
#             "n_cells_raster": n_cells_raster,
#             "frac_core_assigned": frac_core_assigned,
#             "n_unique_core_cells": n_unique_core_cells,
#         }
#         with open(os.path.join(out_dir, "tile_meta.json"), "w") as f:
#             json.dump(meta, f, indent=2)
#         print("[DEBUG] wrote tile_meta.json", flush=True)

#         write_debug_pdf(out_dir)
#         write_surface_pdf(out_dir, max_cells=int(args.surface_max_cells), seed=0, alpha=float(args.surface_alpha))

#         print(
#             f"[DONE] tile={args.tile_id} out={out_dir} "
#             f"assigned_frac={frac_core_assigned:.3f} unique_core_cells={n_unique_core_cells}",
#             flush=True,
#         )

#     except Exception as e:
#         err_path = os.path.join(out_dir, "postprocess_error.txt")
#         with open(err_path, "w") as f:
#             f.write(f"Tile {args.tile_id} post-processing failure\n")
#             f.write(f"Exception: {repr(e)}\n\n")
#             f.write(traceback.format_exc())

#         print(f"[ERROR] post-Baysor failure for tile {args.tile_id}: {repr(e)}", flush=True)
#         print(traceback.format_exc(), flush=True)
#         print(f"[ERROR] traceback saved to {err_path}", flush=True)
#         raise


# if __name__ == "__main__":
#     main()