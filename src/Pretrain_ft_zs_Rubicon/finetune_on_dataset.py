#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.cuda.amp import autocast

from train_pretrained_multidataset import (
    set_seed,
    read_manifest,
    load_tile_specs_from_json,
    read_halo_df,
    build_gene_mask_for_dataset,
    make_training_sample_for_tile,
    sample_tv_coords,
)

from cellseg_core import (
    FullModel,
    onehot_from_genes,
    make_count_feat,
    knn_indices_radius,
    gather_knn,
    focal_bce_with_logits,
    dice_loss_probs,
    tv_loss_3d,
    vec_smoothness_loss,
    save_ckpt,
)


# ------------------------------------------------------------
# helpers
# ------------------------------------------------------------
def load_gene_vocab(path: str) -> list[str]:
    with open(path, "r") as f:
        genes = json.load(f)
    if not isinstance(genes, list) or len(genes) == 0:
        raise ValueError(f"Invalid gene vocab JSON: {path}")
    return [str(g) for g in genes]


def load_pretrained_cfg_and_genes(pretrained_ckpt: str, fallback_genes: list[str]) -> tuple[dict, list[str]]:
    ckpt = torch.load(pretrained_ckpt, map_location="cpu")
    cfg = ckpt.get("cfg", {})
    ckpt_genes = ckpt.get("genes", None)

    if ckpt_genes is not None:
        genes = [str(g) for g in ckpt_genes]
    else:
        genes = fallback_genes

    if len(genes) == 0:
        raise ValueError("Could not determine gene vocabulary from ckpt or gene_vocab_json")

    return cfg, genes


def build_model_from_ckpt(pretrained_ckpt: str, genes: list[str], device: torch.device) -> tuple[FullModel, dict]:
    ckpt = torch.load(pretrained_ckpt, map_location="cpu")
    cfg = ckpt.get("cfg", {})

    model = FullModel(
        gene_dim=len(genes),
        emb_dim=int(cfg.get("emb_dim", 64)),
        attn_sigma=float(cfg.get("attn_sigma", 3.0)),
        pe_num_bands=int(cfg.get("pe_num_bands", 6)),
        pe_include_input=bool(cfg.get("pe_include_input", True)),
        pe_base=float(cfg.get("pe_base", 2.0)),
        pe_scale=float(cfg.get("pe_scale", 1.0)),
        pe_use_pi=bool(cfg.get("pe_use_pi", True)),
        attn_count_beta=float(cfg.get("attn_count_beta", 0.75)),
        empty_logit=float(cfg.get("empty_logit", -10.0)),
        offset_max=float(cfg.get("offset_max", 32.0)),
    ).to(device)

    # Support both checkpoint formats:
    # 1) {"model": state_dict, "genes": ..., "cfg": ...}
    # 2) {"model_state": state_dict, ...}
    if "model" in ckpt:
        state = ckpt["model"]
    elif "model_state" in ckpt:
        state = ckpt["model_state"]
    else:
        state = ckpt

    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[CKPT] loaded: {pretrained_ckpt}", flush=True)
    if missing:
        print(f"[CKPT] missing keys: {len(missing)}", flush=True)
    if unexpected:
        print(f"[CKPT] unexpected keys: {len(unexpected)}", flush=True)

    return model, cfg


def split_tiles(tile_ids: list[int], val_frac: float, seed: int) -> tuple[list[int], list[int]]:
    tile_ids = sorted(list(set(int(t) for t in tile_ids)))
    if len(tile_ids) == 0:
        raise ValueError("No tile_ids available after filtering")

    rng = random.Random(seed)
    rng.shuffle(tile_ids)

    # If no validation requested, use all selected tiles for training
    if val_frac <= 0:
        return sorted(tile_ids), []

    if len(tile_ids) == 1:
        return tile_ids, tile_ids

    n_val = int(round(len(tile_ids) * val_frac))
    n_val = max(1, min(n_val, len(tile_ids) - 1))

    val_ids = sorted(tile_ids[:n_val])
    train_ids = sorted(tile_ids[n_val:])
    return train_ids, val_ids


def read_tile_index_subset(tile_index_path: str, dataset_id: str) -> pd.DataFrame:
    df = pd.read_parquet(tile_index_path)

    if "dataset_id" not in df.columns:
        raise ValueError("tile_index parquet must contain a 'dataset_id' column")
    if "tile_id" not in df.columns:
        raise ValueError("tile_index parquet must contain a 'tile_id' column")

    sub = df[df["dataset_id"] == dataset_id].copy().reset_index(drop=True)
    if len(sub) == 0:
        raise ValueError(f"No rows found in tile_index for dataset_id={dataset_id}")

    return sub


def prepare_dataset_config(manifest: list[dict], dataset_id: str, sub_index: pd.DataFrame) -> dict:
    matches = [d for d in manifest if d["dataset_id"] == dataset_id]
    if len(matches) == 0:
        raise ValueError(f"dataset_id={dataset_id} not found in manifest")

    ds = dict(matches[0])

    required_manifest = ["in_csv", "x_col", "y_col", "z_col", "gene_col"]
    for k in required_manifest:
        if k not in ds:
            raise ValueError(f"Manifest entry for {dataset_id} missing required key: {k}")

    if "tiles_json" not in ds or not ds["tiles_json"]:
        if "tiles_json" not in sub_index.columns:
            raise ValueError(
                f"tiles_json not found in manifest or tile_index for dataset_id={dataset_id}"
            )

        vals = [str(x) for x in sub_index["tiles_json"].dropna().unique().tolist()]
        if len(vals) == 0:
            raise ValueError(f"No tiles_json value found in tile_index for dataset_id={dataset_id}")
        if len(vals) > 1:
            raise ValueError(
                f"Multiple tiles_json paths found in tile_index for dataset_id={dataset_id}: {vals}"
            )

        ds["tiles_json"] = vals[0]

    return ds


def load_filtered_tiles(tiles_json: str, allowed_tile_ids: set[int]) -> list:
    tiles, _ = load_tile_specs_from_json(tiles_json)
    if len(allowed_tile_ids) == 0:
        return tiles
    return [t for t in tiles if int(t.tile_id) in allowed_tile_ids]


def empty_metrics() -> dict:
    return {
        "total": 0.0,
        "focal": 0.0,
        "mse": 0.0,
        "dice": 0.0,
        "center": 0.0,
        "off": 0.0,
        "tv": 0.0,
        "off_smooth": 0.0,
        "used_steps": 0,
        "skipped_steps": 0,
    }


def run_phase(
    phase: str,
    model: FullModel,
    optimizer: torch.optim.Optimizer | None,
    ds_cfg: dict,
    tiles: list,
    dataset_gene_mask: np.ndarray,
    genes: list[str],
    args,
    device: torch.device,
    rng: np.random.Generator,
    amp_enabled: bool,
    steps: int,
):
    is_train = optimizer is not None
    model.train(is_train)

    metrics = empty_metrics()

    if len(tiles) == 0:
        raise ValueError(f"No tiles available for phase={phase}")

    for step in range(1, steps + 1):
        tile = tiles[int(rng.integers(0, len(tiles)))]

        df = read_halo_df(
            ds_cfg["in_csv"],
            tile,
            ds_cfg["x_col"],
            ds_cfg["y_col"],
            ds_cfg["z_col"],
            ds_cfg["gene_col"],
            chunksize=args.csv_chunksize,
            skip_blank=args.skip_blank,
        )

        if len(df) < 100:
            metrics["skipped_steps"] += 1
            continue

        sample = make_training_sample_for_tile(df, tile, args, rng)
        if sample is None:
            metrics["skipped_steps"] += 1
            continue

        pts_xyz = df[["x", "y", "z"]].to_numpy(np.float32)

        pts_gene = onehot_from_genes(df["gene"], genes).astype(np.float32)
        pts_gene *= dataset_gene_mask[None, :]

        pts_cnt = np.ones((pts_xyz.shape[0],), np.float32)
        pts_cnt_feat = make_count_feat(pts_cnt, "log1p", 20.0)
        pts_cnt_feat = (pts_cnt_feat / (float(np.mean(pts_cnt_feat)) + 1e-6)).astype(np.float32)

        pts_xyz_t = torch.from_numpy(pts_xyz).to(device).float()
        pts_gene_t = torch.from_numpy(pts_gene).to(device).float()
        pts_cnt_t = torch.from_numpy(pts_cnt_feat).to(device).float()

        q_occ = torch.from_numpy(sample["q_occ_np"]).to(device).float()
        q_cen = torch.from_numpy(sample["q_cen_np"]).to(device).float()

        fg_soft_t = torch.from_numpy(sample["fg_soft_flat"]).to(device).float()
        fg_bin_t = (fg_soft_t >= float(args.fg_bin_thr)).float()
        cen_tgt_t = torch.from_numpy(sample["cen_tgt_flat"]).to(device).float()

        off_tgt = torch.from_numpy(sample["off_tgt_np"]).to(device).float()
        off_valid = torch.from_numpy(sample["off_valid_np"]).to(device).float()
        off_mask = ((fg_soft_t >= float(args.off_sup_fg_min)).float() * off_valid).unsqueeze(-1)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with autocast(enabled=amp_enabled):
                pts_emb = model.forward_points(pts_xyz_t, pts_gene_t, pts_cnt_t)

                # Occupancy + offset
                idx_occ, valid_occ = knn_indices_radius(q_occ, pts_xyz_t, args.knn_k, args.knn_r)
                rel_occ, emb_occ, cnt_occ, valid_occ = gather_knn(
                    pts_xyz_t, pts_emb, pts_cnt_t, q_occ, idx_occ, valid_occ
                )
                occ_logit, _, off_pred = model.field(rel_occ, emb_occ, cnt_occ, valid_mask=valid_occ)
                occ_logit = occ_logit.squeeze(-1)
                occ_prob = torch.sigmoid(occ_logit)

                loss_focal = focal_bce_with_logits(occ_logit, fg_bin_t)
                loss_mse = torch.mean((occ_prob - fg_soft_t) ** 2)
                loss_dice = dice_loss_probs(occ_prob, fg_bin_t)

                # Center
                idx_c, valid_c = knn_indices_radius(q_cen, pts_xyz_t, args.knn_k, args.knn_r)
                rel_c, emb_c, cnt_c, valid_c = gather_knn(
                    pts_xyz_t, pts_emb, pts_cnt_t, q_cen, idx_c, valid_c
                )
                _, cen_logit, _ = model.field(rel_c, emb_c, cnt_c, valid_mask=valid_c)
                cen_logit = cen_logit.squeeze(-1)
                loss_cen = torch.nn.functional.binary_cross_entropy_with_logits(cen_logit, cen_tgt_t)

                # Offset
                denom_sup = off_mask.sum().clamp_min(1.0)
                loss_off = torch.nn.functional.smooth_l1_loss(
                    off_pred * off_mask, off_tgt * off_mask, reduction="sum"
                ) / denom_sup

                # TV + vector smoothness
                loss_tv = torch.tensor(0.0, device=device)
                loss_vsm = torch.tensor(0.0, device=device)
                if args.tv_weight > 0 or args.off_smooth_weight > 0:
                    crop_xyz, (cz, cy, cx) = sample_tv_coords(
                        sample["meta"], rng, args.tv_crop_z, args.tv_crop_y, args.tv_crop_x
                    )
                    q_tv = torch.from_numpy(crop_xyz).to(device).float()
                    idx_tv, valid_tv = knn_indices_radius(q_tv, pts_xyz_t, args.knn_k, args.knn_r)
                    rel_tv, emb_tv, cnt_tv, valid_tv = gather_knn(
                        pts_xyz_t, pts_emb, pts_cnt_t, q_tv, idx_tv, valid_tv
                    )
                    occ_tv_logit, _cen_tv, off_tv = model.field(rel_tv, emb_tv, cnt_tv, valid_mask=valid_tv)

                    if args.tv_weight > 0:
                        p_tv = torch.sigmoid(occ_tv_logit.squeeze(-1)).reshape(cz, cy, cx)
                        loss_tv = tv_loss_3d(p_tv)

                    if args.off_smooth_weight > 0:
                        off_tv = off_tv.reshape(cz, cy, cx, 3)
                        loss_vsm = vec_smoothness_loss(off_tv)

                loss = (
                    args.focal_weight * loss_focal
                    + args.mse_weight * loss_mse
                    + args.dice_weight * loss_dice
                    + args.center_weight * loss_cen
                    + args.off_weight * loss_off
                    + args.tv_weight * loss_tv
                    + args.off_smooth_weight * loss_vsm
                )

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

        metrics["total"] += float(loss.item())
        metrics["focal"] += float(loss_focal.item())
        metrics["mse"] += float(loss_mse.item())
        metrics["dice"] += float(loss_dice.item())
        metrics["center"] += float(loss_cen.item())
        metrics["off"] += float(loss_off.item())
        metrics["tv"] += float(loss_tv.item())
        metrics["off_smooth"] += float(loss_vsm.item())
        metrics["used_steps"] += 1

        if args.print_every > 0 and (step % args.print_every == 0):
            denom = max(1, metrics["used_steps"])
            print(
                f"[{phase.upper()} step={step:04d}] "
                f"tile={tile.tile_id} n={len(df)} "
                f"total={metrics['total']/denom:.4f}",
                flush=True,
            )

    denom = max(1, metrics["used_steps"])
    return {
        "total": metrics["total"] / denom,
        "focal": metrics["focal"] / denom,
        "mse": metrics["mse"] / denom,
        "dice": metrics["dice"] / denom,
        "center": metrics["center"] / denom,
        "off": metrics["off"] / denom,
        "tv": metrics["tv"] / denom,
        "off_smooth": metrics["off_smooth"] / denom,
        "used_steps": metrics["used_steps"],
        "skipped_steps": metrics["skipped_steps"],
    }


# ------------------------------------------------------------
# main
# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tile_index", required=True)
    ap.add_argument("--gene_vocab_json", required=True)
    ap.add_argument("--pretrained_ckpt", required=True)
    ap.add_argument("--dataset_id", required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.set_defaults(amp=True)

    # schedule
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps_per_epoch", type=int, default=500)
    ap.add_argument("--val_steps", type=int, default=100)
    ap.add_argument("--print_every", type=int, default=10)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument(
        "--max_tiles",
        type=int,
        default=64,
        help="Maximum number of tiles to use for finetuning. 0 means use all tiles.",
    )

    # backward-compatible old args (unused)
    ap.add_argument("--batch_size", type=int, default=1, help="Unused; kept for backward compatibility")
    ap.add_argument("--num_workers", type=int, default=0, help="Unused; kept for backward compatibility")

    # optimizer
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    # data
    ap.add_argument("--csv_chunksize", type=int, default=2_000_000)
    ap.add_argument("--skip_blank", action="store_true")
    ap.set_defaults(skip_blank=True)

    # voxelization
    ap.add_argument("--voxel_xy", type=float, default=1.0)
    ap.add_argument("--voxel_z", type=float, default=1.0)

    # pseudo-target generation
    ap.add_argument("--dens_sigma_xy", type=float, default=0.8)
    ap.add_argument("--dens_sigma_z", type=float, default=0.4)
    ap.add_argument("--pseudo_rel_thr", type=float, default=0.010)
    ap.add_argument("--pseudo_abs_thr", type=float, default=0.0)
    ap.add_argument("--center_min_dist_xy", type=int, default=1)
    ap.add_argument("--center_min_dist_z", type=int, default=1)
    ap.add_argument("--pseudo_max_centers", type=int, default=0)
    ap.add_argument("--center_tgt_sigma_xy", type=float, default=1.5)
    ap.add_argument("--center_tgt_sigma_z", type=float, default=0.8)

    # soft fg
    ap.add_argument("--fg_soft_q", type=float, default=0.995)
    ap.add_argument("--fg_soft_log", action="store_true")
    ap.set_defaults(fg_soft_log=True)
    ap.add_argument("--fg_bin_thr", type=float, default=0.25)

    # knn
    ap.add_argument("--knn_k", type=int, default=16)
    ap.add_argument("--knn_r", type=float, default=8.0)

    # batches
    ap.add_argument("--batch_occ", type=int, default=4096)
    ap.add_argument("--batch_center", type=int, default=4096)

    # losses
    ap.add_argument("--focal_weight", type=float, default=1.0)
    ap.add_argument("--mse_weight", type=float, default=0.75)
    ap.add_argument("--dice_weight", type=float, default=0.5)
    ap.add_argument("--center_weight", type=float, default=1.0)
    ap.add_argument("--tv_weight", type=float, default=0.05)
    ap.add_argument("--off_weight", type=float, default=1.0)
    ap.add_argument("--off_smooth_weight", type=float, default=0.10)
    ap.add_argument("--off_sup_max_dist", type=float, default=25.0)
    ap.add_argument("--off_sup_fg_min", type=float, default=0.15)

    # tv crop
    ap.add_argument("--tv_crop_x", type=int, default=16)
    ap.add_argument("--tv_crop_y", type=int, default=16)
    ap.add_argument("--tv_crop_z", type=int, default=4)

    # checkpoint output
    ap.add_argument("--save_gene_vocab_with_ckpt", action="store_true")
    ap.set_defaults(save_gene_vocab_with_ckpt=True)

    args = ap.parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # manifest + tile index + selected dataset
    # --------------------------------------------------------
    manifest = read_manifest(args.manifest)
    sub_index = read_tile_index_subset(args.tile_index, args.dataset_id)
    ds_cfg = prepare_dataset_config(manifest, args.dataset_id, sub_index)

    print("[DEBUG] dataset_id:", args.dataset_id, flush=True)
    print("[DEBUG] ds_cfg keys:", sorted(ds_cfg.keys()), flush=True)
    print("[DEBUG] ds_cfg tiles_json:", ds_cfg.get("tiles_json", None), flush=True)

    allowed_tile_ids = set(int(x) for x in sub_index["tile_id"].tolist())

    tiles_all = load_filtered_tiles(ds_cfg["tiles_json"], allowed_tile_ids)
    if len(tiles_all) == 0:
        raise ValueError(f"No matching tiles from tiles_json for dataset_id={args.dataset_id}")

    tile_ids = [int(t.tile_id) for t in tiles_all]

    # --------------------------------------------------------
    # limit number of tiles used for finetuning
    # --------------------------------------------------------
    if args.max_tiles > 0 and len(tile_ids) > args.max_tiles:
        subsample_rng = random.Random(args.seed)
        tile_ids = sorted(subsample_rng.sample(tile_ids, args.max_tiles))
        print(
            f"[SUBSAMPLE] Using {len(tile_ids)} tiles out of {len(tiles_all)} available tiles",
            flush=True,
        )
    else:
        print(
            f"[SUBSAMPLE] Using all {len(tile_ids)} available tiles",
            flush=True,
        )

    selected_tile_ids = set(tile_ids)
    tiles_all = [t for t in tiles_all if int(t.tile_id) in selected_tile_ids]

    train_tile_ids, val_tile_ids = split_tiles(tile_ids, args.val_frac, args.seed)

    train_tile_id_set = set(train_tile_ids)
    val_tile_id_set = set(val_tile_ids)

    train_tiles = [t for t in tiles_all if int(t.tile_id) in train_tile_id_set]
    val_tiles = [t for t in tiles_all if int(t.tile_id) in val_tile_id_set]

    print(
        f"[DATASET] {args.dataset_id}: selected_tiles={len(tiles_all)} "
        f"train_tiles={len(train_tiles)} val_tiles={len(val_tiles)}",
        flush=True,
    )

    # Save filtered index and split
    sub_index = sub_index[sub_index["tile_id"].isin(selected_tile_ids)].copy().reset_index(drop=True)

    sub_index_path = out_dir / f"tile_index_{args.dataset_id}.parquet"
    sub_index.to_parquet(sub_index_path, index=False)

    pd.DataFrame({
        "split": (["train"] * len(train_tile_ids)) + (["val"] * len(val_tile_ids)),
        "tile_id": train_tile_ids + val_tile_ids,
    }).to_csv(out_dir / f"tile_split_{args.dataset_id}.csv", index=False)

    # --------------------------------------------------------
    # genes + dataset mask + model
    # --------------------------------------------------------
    fallback_genes = load_gene_vocab(args.gene_vocab_json)
    _pretrained_cfg_unused, genes = load_pretrained_cfg_and_genes(args.pretrained_ckpt, fallback_genes)
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    dataset_gene_mask = build_gene_mask_for_dataset(
        ds_cfg["in_csv"],
        ds_cfg["gene_col"],
        gene_to_idx,
    )
    print(
        f"[MASK] {args.dataset_id}: {int(dataset_gene_mask.sum())}/{len(genes)} genes present",
        flush=True,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.amp) and (device.type == "cuda")

    model, ckpt_cfg = build_model_from_ckpt(args.pretrained_ckpt, genes, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    train_args = args

    hist = []
    best_val = float("inf")
    best_ckpt = out_dir / f"finetuned_{args.dataset_id}_best.pt"
    last_ckpt = out_dir / f"finetuned_{args.dataset_id}_last.pt"

    rng_train = np.random.default_rng(args.seed)
    rng_val = np.random.default_rng(args.seed + 111)

    for epoch in range(1, args.epochs + 1):
        print(f"\n[FINETUNE] epoch {epoch}/{args.epochs}", flush=True)

        tr = run_phase(
            phase="train",
            model=model,
            optimizer=optimizer,
            ds_cfg=ds_cfg,
            tiles=train_tiles,
            dataset_gene_mask=dataset_gene_mask,
            genes=genes,
            args=train_args,
            device=device,
            rng=rng_train,
            amp_enabled=amp_enabled,
            steps=args.steps_per_epoch,
        )

        # Safe handling when no validation tiles are requested
        if len(val_tiles) > 0 and args.val_steps > 0:
            with torch.no_grad():
                va = run_phase(
                    phase="val",
                    model=model,
                    optimizer=None,
                    ds_cfg=ds_cfg,
                    tiles=val_tiles,
                    dataset_gene_mask=dataset_gene_mask,
                    genes=genes,
                    args=train_args,
                    device=device,
                    rng=rng_val,
                    amp_enabled=amp_enabled,
                    steps=args.val_steps,
                )
        else:
            va = empty_metrics()
            print("[VAL] skipped because no validation tiles were selected", flush=True)

        row = {"epoch": epoch}
        row.update({f"train_{k}": v for k, v in tr.items()})
        row.update({f"val_{k}": v for k, v in va.items()})
        hist.append(row)

        print(
            f"[FINETUNE {args.dataset_id}] "
            f"epoch={epoch} "
            f"train_total={tr['total']:.4f} "
            f"val_total={va['total']:.4f} "
            f"train_used={tr['used_steps']} "
            f"val_used={va['used_steps']}",
            flush=True,
        )

        common_ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "args": vars(args),
            "cfg": {
                "emb_dim": int(ckpt_cfg.get("emb_dim", 64)),
                "attn_sigma": float(ckpt_cfg.get("attn_sigma", 3.0)),
                "pe_num_bands": int(ckpt_cfg.get("pe_num_bands", 6)),
                "pe_include_input": bool(ckpt_cfg.get("pe_include_input", True)),
                "pe_base": float(ckpt_cfg.get("pe_base", 2.0)),
                "pe_scale": float(ckpt_cfg.get("pe_scale", 1.0)),
                "pe_use_pi": bool(ckpt_cfg.get("pe_use_pi", True)),
                "attn_count_beta": float(ckpt_cfg.get("attn_count_beta", 0.75)),
                "empty_logit": float(ckpt_cfg.get("empty_logit", -10.0)),
                "offset_max": float(ckpt_cfg.get("offset_max", 32.0)),
            },
            "genes": genes if args.save_gene_vocab_with_ckpt else None,
            "dataset_id": args.dataset_id,
        }

        torch.save(common_ckpt, last_ckpt)

        # If validation is skipped, use training loss to decide "best"
        score_for_best = va["total"] if len(val_tiles) > 0 else tr["total"]
        if score_for_best < best_val:
            best_val = score_for_best
            torch.save(common_ckpt, best_ckpt)

        pd.DataFrame(hist).to_csv(out_dir / f"finetune_history_{args.dataset_id}.csv", index=False)

    export_ckpt = out_dir / f"finetuned_{args.dataset_id}_best_cellsegcore.pt"
    save_ckpt(
        str(export_ckpt),
        model,
        genes,
        {
            "emb_dim": int(ckpt_cfg.get("emb_dim", 64)),
            "attn_sigma": float(ckpt_cfg.get("attn_sigma", 3.0)),
            "pe_num_bands": int(ckpt_cfg.get("pe_num_bands", 6)),
            "pe_include_input": bool(ckpt_cfg.get("pe_include_input", True)),
            "pe_base": float(ckpt_cfg.get("pe_base", 2.0)),
            "pe_scale": float(ckpt_cfg.get("pe_scale", 1.0)),
            "pe_use_pi": bool(ckpt_cfg.get("pe_use_pi", True)),
            "attn_count_beta": float(ckpt_cfg.get("attn_count_beta", 0.75)),
            "empty_logit": float(ckpt_cfg.get("empty_logit", -10.0)),
            "offset_max": float(ckpt_cfg.get("offset_max", 32.0)),
        },
    )

    print("Saved:", best_ckpt)
    print("Saved:", last_ckpt)
    print("Saved:", export_ckpt)


if __name__ == "__main__":
    main()