#!/usr/bin/env python3
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_assignments", required=True, help="output/transcript_assignments_global.parquet")
    ap.add_argument("--min_transcripts", type=int, default=5)
    ap.add_argument("--out_keep_ids", required=True, help="output/keep_global_cell_ids.npy")
    ap.add_argument("--out_filtered", required=True, help="output/transcript_assignments_global.filtered.parquet")
    args = ap.parse_args()

    df = pd.read_parquet(args.in_assignments, columns=["global_cell_id", "x", "y", "z", "gene", "tile_id", "tile_local_cell"])
    # Si tienes global_cell_id=0 o -1 como background, quítalo
    df = df[df["global_cell_id"].astype(np.int64) > 0].copy()

    counts = df.groupby("global_cell_id", sort=False).size().rename("n_transcripts").reset_index()
    keep = counts[counts["n_transcripts"] >= int(args.min_transcripts)]["global_cell_id"].to_numpy(np.int64)

    np.save(args.out_keep_ids, keep)

    df_f = df[df["global_cell_id"].isin(keep)].copy()
    df_f.to_parquet(args.out_filtered, index=False)

    print("min_transcripts:", int(args.min_transcripts))
    print("kept global cells:", int(len(keep)))
    print("kept transcripts:", int(len(df_f)))

if __name__ == "__main__":
    main()



