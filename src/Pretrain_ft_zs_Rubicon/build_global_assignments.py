# build_global_assignments.py
import os, glob, argparse
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles_root", required=True)
    ap.add_argument("--mapping_parquet", required=True)
    ap.add_argument("--out_parquet", required=True)
    args = ap.parse_args()

    mapping = pd.read_parquet(args.mapping_parquet)
    parts = []
    for p in glob.glob(os.path.join(args.tiles_root, "tile_*", "transcript_assignments_core.parquet")): #transcript_assignments_core.parquet
        parts.append(pd.read_parquet(p))
    assign = pd.concat(parts, ignore_index=True)

    assign = assign.merge(mapping, on=["tile_id", "tile_local_cell"], how="left")
    assign["global_cell_id"] = assign["global_cell_id"].fillna(0).astype("int32")
    os.makedirs(os.path.dirname(os.path.abspath(args.out_parquet)), exist_ok=True)
    assign.to_parquet(args.out_parquet, index=False)
    print("Wrote:", args.out_parquet)
    print(assign.head())

if __name__ == "__main__":
    main()
