#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="datasets_manifest.json")
    ap.add_argument("--out_root", required=True, help="Root folder for all dataset tile JSONs")
    ap.add_argument("--make_tiles_py", default="make_tiles.py")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    with open(args.manifest, "r") as f:
        manifest = json.load(f)

    if not isinstance(manifest, list) or len(manifest) == 0:
        raise ValueError("Manifest must be a non-empty list")

    for ds in manifest:
        dataset_id = ds["dataset_id"]
        ds_dir = out_root / dataset_id
        ds_dir.mkdir(parents=True, exist_ok=True)

        out_json = ds_dir / "tiles.json"

        cmd = [
            "python", args.make_tiles_py,
            "--in_csv", ds["in_csv"],
            "--out_json", str(out_json),
            "--x_col", ds["x_col"],
            "--y_col", ds["y_col"],
            "--z_col", ds["z_col"],
            "--gene_col", ds["gene_col"],
            "--tile_xy", str(ds.get("tile_xy", 250.0)),
            "--halo_xy", str(ds.get("halo_xy", 60.0)),
            "--halo_z", str(ds.get("halo_z", 2.0)),
            "--min_halo_transcripts", str(ds.get("min_halo_transcripts", 500)),
        ]

        print(f"\n[BUILD_TILES] {dataset_id}")
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

        # write dataset meta next to tiles.json
        with open(ds_dir / "dataset_meta.json", "w") as f:
            json.dump(ds, f, indent=2)

    print("\n[DONE] built tiles for all datasets")


if __name__ == "__main__":
    main()