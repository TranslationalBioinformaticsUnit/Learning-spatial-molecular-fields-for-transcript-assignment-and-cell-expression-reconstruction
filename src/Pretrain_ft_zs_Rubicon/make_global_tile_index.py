#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tiles_root", required=True, help="Root from build_multidataset_tiles.py")
    ap.add_argument("--out_parquet", required=True)
    args = ap.parse_args()

    with open(args.manifest, "r") as f:
        manifest = json.load(f)

    rows = []
    tiles_root = Path(args.tiles_root)

    for ds in manifest:
        dataset_id = ds["dataset_id"]
        tiles_json = tiles_root / dataset_id / "tiles.json"
        if not tiles_json.exists():
            raise FileNotFoundError(tiles_json)

        with open(tiles_json, "r") as f:
            obj = json.load(f)

        tiles = obj["tiles"]
        for tile_id, tile in enumerate(tiles):
            rows.append({
                "dataset_id": dataset_id,
                "platform": ds.get("platform", "unknown"),
                "in_csv": ds["in_csv"],
                "tiles_json": str(tiles_json),
                "tile_id": int(tile_id),
                "x_col": ds["x_col"],
                "y_col": ds["y_col"],
                "z_col": ds["z_col"],
                "gene_col": ds["gene_col"],
                "tile_xy": float(ds.get("tile_xy", 250.0)),
                "halo_xy": float(ds.get("halo_xy", 60.0)),
                "halo_z": float(ds.get("halo_z", 2.0)),
                "min_halo_transcripts": int(ds.get("min_halo_transcripts", 500)),
                "core_min_xyz": tile["core_min_xyz"],
                "core_max_xyz": tile["core_max_xyz"],
                "halo_min_xyz": tile["halo_min_xyz"],
                "halo_max_xyz": tile["halo_max_xyz"],
            })

    df = pd.DataFrame(rows)
    out_path = Path(args.out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    print("Wrote:", out_path)
    print("Total tiles:", len(df))
    print("\nTiles per dataset:")
    print(df.groupby("dataset_id").size())


if __name__ == "__main__":
    main()