#Accepts missing tiles
# merge_tiles.py
from __future__ import annotations

import os, json, argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class UnionFind:
    def __init__(self):
        self.parent = {}
        self.rank = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


# ----------------------------
# IO helpers (robust to missing/corrupt tiles)
# ----------------------------
REQUIRED_FILES = ("tile_meta.json", "pred_instance_labels_zyx_halo.npy")


def tile_dir_for(root: str, tid: int) -> str:
    return os.path.join(root, f"tile_{tid:06d}")


def has_tile_outputs(tile_dir: str) -> bool:
    """
    A tile is usable only if it contains non-empty required outputs.
    """
    for fn in REQUIRED_FILES:
        p = os.path.join(tile_dir, fn)
        if not os.path.exists(p):
            return False
        try:
            if os.path.getsize(p) <= 0:
                return False
        except OSError:
            return False
    return True


def load_meta(tile_dir: str) -> Dict:
    with open(os.path.join(tile_dir, "tile_meta.json"), "r") as f:
        return json.load(f)


def safe_load_inst(tile_dir: str) -> Optional[np.ndarray]:
    """
    Load instance labels, returning None if missing/corrupt.
    """
    p = os.path.join(tile_dir, "pred_instance_labels_zyx_halo.npy")
    try:
        arr = np.load(p)
        if arr is None:
            return None
        # basic sanity
        if arr.ndim != 3:
            return None
        return arr.astype(np.int32, copy=False)
    except Exception:
        return None


# ----------------------------
# Geometry utilities
# ----------------------------
def tiles_overlap_xy(metaA: Dict, metaB: Dict) -> bool:
    ax0, ay0, _ = metaA["core_min_xyz"]
    ax1, ay1, _ = metaA["core_max_xyz"]
    bx0, by0, _ = metaB["core_min_xyz"]
    bx1, by1, _ = metaB["core_max_xyz"]
    return (ax0 <= bx1 and ax1 >= bx0 and ay0 <= by1 and ay1 >= by0)


def overlap_world_box(metaA: Dict, metaB: Dict):
    # overlap in halo space (we merge using halo grids)
    ax0, ay0, az0 = metaA["halo_min_xyz"]
    ax1, ay1, az1 = metaA["halo_max_xyz"]
    bx0, by0, bz0 = metaB["halo_min_xyz"]
    bx1, by1, bz1 = metaB["halo_max_xyz"]

    ox0, oy0, oz0 = max(ax0, bx0), max(ay0, by0), max(az0, bz0)
    ox1, oy1, oz1 = min(ax1, bx1), min(ay1, by1), min(az1, bz1)
    if ox1 <= ox0 or oy1 <= oy0 or oz1 <= oz0:
        return None
    return (ox0, oy0, oz0, ox1, oy1, oz1)


def world_to_halo_slices(meta: Dict, box):
    x0, y0, z0 = meta["halo_min_xyz"]
    voxel_xy = float(meta["voxel_xy"])
    voxel_z = float(meta["voxel_z"])
    Z, Y, X = meta["shape_zyx"]

    ox0, oy0, oz0, ox1, oy1, oz1 = box
    ix0 = int(np.floor((ox0 - x0) / voxel_xy)); ix1 = int(np.ceil((ox1 - x0) / voxel_xy))
    iy0 = int(np.floor((oy0 - y0) / voxel_xy)); iy1 = int(np.ceil((oy1 - y0) / voxel_xy))
    iz0 = int(np.floor((oz0 - z0) / voxel_z));  iz1 = int(np.ceil((oz1 - z0) / voxel_z))

    ix0 = max(0, min(X, ix0)); ix1 = max(0, min(X, ix1))
    iy0 = max(0, min(Y, iy0)); iy1 = max(0, min(Y, iy1))
    iz0 = max(0, min(Z, iz0)); iz1 = max(0, min(Z, iz1))

    return slice(iz0, iz1), slice(iy0, iy1), slice(ix0, ix1)


# ----------------------------
# Overlap merging
# ----------------------------
def compute_overlap_links(instA: np.ndarray, instB: np.ndarray, iou_thr: float = 0.2, min_overlap_vox: int = 25):
    """
    Return list of (labA, labB) pairs to merge based on IoU in overlap region.
    """
    A = instA.reshape(-1)
    B = instB.reshape(-1)
    m = (A > 0) & (B > 0)
    if not np.any(m):
        return []

    A = A[m].astype(np.int64)
    B = B[m].astype(np.int64)

    # contingency counts
    pairs, counts = np.unique(np.stack([A, B], axis=1), axis=0, return_counts=True)
    pair_counts = {(int(a), int(b)): int(c) for (a, b), c in zip(pairs, counts)}

    # marginal counts
    a_ids, a_counts = np.unique(A, return_counts=True)
    b_ids, b_counts = np.unique(B, return_counts=True)
    a_count = {int(i): int(c) for i, c in zip(a_ids, a_counts)}
    b_count = {int(i): int(c) for i, c in zip(b_ids, b_counts)}

    links = []
    for (a, b), inter in pair_counts.items():
        if inter < int(min_overlap_vox):
            continue
        union = a_count[a] + b_count[b] - inter
        iou = inter / max(1, union)
        if iou >= float(iou_thr):
            links.append((a, b, iou, inter))

    # keep strongest link per a and per b (avoid crazy merges)
    best_a = {}
    best_b = {}
    for a, b, iou, inter in sorted(links, key=lambda x: (-x[2], -x[3])):
        if a in best_a or b in best_b:
            continue
        best_a[a] = (b, iou)
        best_b[b] = (a, iou)
    return [(a, b) for a, (b, _) in best_a.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles_json", required=True)
    ap.add_argument("--tiles_root", required=True)
    ap.add_argument("--out_parquet", required=True)

    ap.add_argument("--iou_thr", type=float, default=0.2)
    ap.add_argument("--min_overlap_vox", type=int, default=25)

    # new options
    ap.add_argument("--skip_missing", action="store_true", help="Skip tiles missing required outputs.")
    ap.set_defaults(skip_missing=True)
    ap.add_argument("--verbose_missing", action="store_true", help="Print missing tile IDs (first 50).")
    ap.set_defaults(verbose_missing=True)

    args = ap.parse_args()

    with open(args.tiles_json, "r") as f:
        tiles_obj = json.load(f)
    tiles = tiles_obj["tiles"]

    # Discover usable tiles: must have meta + instance grid
    metas: Dict[int, Dict] = {}
    tile_dirs: Dict[int, str] = {}
    missing: List[int] = []

    for t in tiles:
        tid = int(t["tile_id"])
        d = tile_dir_for(args.tiles_root, tid)

        if args.skip_missing and not has_tile_outputs(d):
            missing.append(tid)
            continue

        # meta must exist; if missing/corrupt, skip
        meta_path = os.path.join(d, "tile_meta.json")
        if not os.path.exists(meta_path):
            missing.append(tid)
            continue
        try:
            metas[tid] = load_meta(d)
            tile_dirs[tid] = d
        except Exception:
            missing.append(tid)
            continue

    tids = sorted(metas.keys())
    print(f"Usable tile outputs: {len(tids)} (skipping {len(missing)} missing/corrupt)")

    if args.verbose_missing and missing:
        miss_sorted = sorted(missing)
        print("First missing tile_ids:", miss_sorted[:50])

    if len(tids) == 0:
        raise RuntimeError("No usable tiles found. Check tiles_root path and output filenames.")

    uf = UnionFind()

    # Merge neighbors by overlap IoU, skipping any missing tiles
    for i, ta in enumerate(tids):
        metaA = metas[ta]
        dirA = tile_dirs[ta]

        # Load instA once per ta to avoid re-loading it for every tb
        instA_full = safe_load_inst(dirA)
        if instA_full is None:
            # treat as missing/corrupt and continue
            continue

        for tb in tids[i + 1:]:
            metaB = metas[tb]

            # quick reject: no halo overlap
            box = overlap_world_box(metaA, metaB)
            if box is None:
                continue

            dirB = tile_dirs[tb]
            instB_full = safe_load_inst(dirB)
            if instB_full is None:
                continue

            zsa, ysa, xsa = world_to_halo_slices(metaA, box)
            zsb, ysb, xsb = world_to_halo_slices(metaB, box)

            ovA = instA_full[zsa, ysa, xsa]
            ovB = instB_full[zsb, ysb, xsb]

            links = compute_overlap_links(
                ovA, ovB,
                iou_thr=float(args.iou_thr),
                min_overlap_vox=int(args.min_overlap_vox),
            )
            if links:
                for la, lb in links:
                    uf.union((ta, int(la)), (tb, int(lb)))

    # Assign global IDs by connected components (only over usable tiles)
    reps: Dict[Tuple[int, int], int] = {}
    gid = 1

    # Cache unique labels per tile (avoid re-reading .npy multiple times)
    tile_labels: Dict[int, np.ndarray] = {}

    for tid in tids:
        inst = safe_load_inst(tile_dirs[tid])
        if inst is None:
            continue
        labs = np.unique(inst)
        labs = labs[labs > 0]
        tile_labels[tid] = labs

        for lab in labs.tolist():
            r = uf.find((tid, int(lab)))
            if r not in reps:
                reps[r] = gid
                gid += 1

    # Write mapping table
    rows = []
    for tid in tids:
        labs = tile_labels.get(tid, None)
        if labs is None:
            continue
        for lab in labs.tolist():
            r = uf.find((tid, int(lab)))
            rows.append((tid, int(lab), int(reps[r])))

    map_df = pd.DataFrame(rows, columns=["tile_id", "tile_local_cell", "global_cell_id"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out_parquet)), exist_ok=True)
    map_df.to_parquet(args.out_parquet, index=False)
    print(f"Wrote mapping: {args.out_parquet} (global cells ~ {map_df['global_cell_id'].nunique()})")


if __name__ == "__main__":
    main()

















