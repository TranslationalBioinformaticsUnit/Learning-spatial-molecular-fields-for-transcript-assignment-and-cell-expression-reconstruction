#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from train_pretrained_multidataset import read_manifest, build_union_gene_vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--max_rows_per_dataset", type=int, default=300000)
    args = ap.parse_args()

    manifest = read_manifest(args.manifest)
    vocab = build_union_gene_vocab(manifest, max_rows_per_dataset=args.max_rows_per_dataset)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(vocab, f, indent=2)

    print("Wrote:", out_path)
    print("Vocab size:", len(vocab))


if __name__ == "__main__":
    main()