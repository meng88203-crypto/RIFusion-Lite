import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import PairedSpacePatchDataset
from losses import fusion_loss
from models.rifusion_lite import RIFusionLite
from utils.image_ops import ensure_dir, rgb_to_ycbcr


def parse_args():
    parser = argparse.ArgumentParser(description="Train RIFusion-Lite on spacecraft VIS/NIR data")
    parser.add_argument("--train_vis_dir", type=str, default="train_data/vi")
    parser.add_argument("--train_nir_dir", type=str, default="train_data/ir")
    parser.add_argument("--save_dir", type=str, default="runs/rifusion_lite_space")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--patch_size", type=int, default=192)
    parser.add_argument("--region_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--lambda_int", type=float, default=6.0)
    parser.add_argument("--lambda_grad", type=float, default=3.0)
    parser.add_argument("--lambda_ssim", type=float, default=0.4)
    parser.add_argument("--lambda_bg", type=float, default=2.0)
    parser.add_argument("--lambda_detail", type=float, default=1.5)
    parser.add_argument("--lambda_weight_prior", type=float, default=0.2)
    parser.add_argument("--lambda_sat", type=float, default=0.05)

    parser.add_argument("--fg_threshold", type=float, default=0.025)
    parser.add_argument("--edge_threshold", type=float, default=0.018)
    parser.add_argument("--bg_threshold", type=float, default=0.015)
    parser.add_argument("--fg_weight", type=float, default=10.0)
    parser.add_argument("--edge_weight", type=float, default=4.0)

    parser.add_argument("--min_mean", type=float, default=0.015)
    parser.add_argument("--min_grad", type=float, default=0.006)
    parser.add_argument("--min_fg_ratio", type=float, default=0.004)
    parser.add_argument("--object_crop_prob", type=float, default=0.88)

    parser.add_argument("--alpha_diff", type=float, default=0.18)
    parser.add_argument("--residual_scale", type=float, default=0.14)
    parser.add_argument("--detail_scale", type=float, default=0.035)
    parser.add_argument("--weight_temperature", type=float, default=1.0)
    parser.add_argument("--weight_prior_strength", type=float, default=3.0)
    parser.add_argument("--disable_black_correct", action="store_true")
    parser.add_argument("--black_percentile", type=float, default=1.0)
    parser.add_argument("--white_percentile", type=float, default=99.9)

    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)

    save_dir = Path(args.save_dir)
    ensure_dir(str(save_dir))
    ensure_dir(str(save_dir / "checkpoints"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = PairedSpacePatchDataset(
        vis_dir=args.train_vis_dir,
        nir_dir=args.train_nir_dir,
        patch_size=args.patch_size,
        retries=120,
        min_mean=args.min_mean,
        min_grad=args.min_grad,
        fg_threshold=args.fg_threshold,
        min_fg_ratio=args.min_fg_ratio,
        object_crop_prob=args.object_crop_prob,
        augment=True,
        use_robust_sampling=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    model = RIFusionLite(
        alpha_diff=args.alpha_diff,
        residual_scale=args.residual_scale,
        detail_scale=args.detail_scale,
        weight_temperature=args.weight_temperature,
        weight_prior_strength=args.weight_prior_strength,
        black_correct=not args.disable_black_correct,
        black_percentile=args.black_percentile,
        white_percentile=args.white_percentile,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
        eta_min=args.lr * 0.05,
    )

    best_loss = float("inf")
    log_csv = save_dir / "train_log.csv"
    fieldnames = [
        "epoch", "lr", "loss_total", "loss_int", "loss_grad", "loss_ssim", "loss_bg",
        "loss_detail", "loss_weight_prior", "loss_sat", "mean_w_vis", "std_w_vis",
        "mean_w_nir", "std_w_nir", "mean_fused", "max_fused", "bg_mean", "sat_ratio",
        "mean_ref", "max_ref", "mean_base", "delta_base_abs",
    ]

    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            model.train()
            running = {k: 0.0 for k in fieldnames if k not in {"epoch", "lr"}}
            steps = 0
            pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}")

            for batch in pbar:
                vis = batch["vis"].to(device, non_blocking=True)
                nir = batch["nir"].to(device, non_blocking=True)
                y_vis, _, _ = rgb_to_ycbcr(vis)

                optimizer.zero_grad(set_to_none=True)
                fused_y, aux = model(y_vis, nir, region_size=args.region_size)
                loss, stats = fusion_loss(
                    fused_y,
                    y_vis,
                    nir,
                    aux,
                    lambda_int=args.lambda_int,
                    lambda_grad=args.lambda_grad,
                    lambda_ssim=args.lambda_ssim,
                    lambda_bg=args.lambda_bg,
                    lambda_detail=args.lambda_detail,
                    lambda_weight_prior=args.lambda_weight_prior,
                    lambda_sat=args.lambda_sat,
                    fg_threshold=args.fg_threshold,
                    edge_threshold=args.edge_threshold,
                    bg_threshold=args.bg_threshold,
                    fg_weight=args.fg_weight,
                    edge_weight=args.edge_weight,
                )
                loss.backward()
                if args.grad_clip and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

                steps += 1
                for k in running:
                    running[k] += stats[k]

                pbar.set_postfix(
                    loss=f"{stats['loss_total']:.4f}",
                    lint=f"{stats['loss_int']:.4f}",
                    lgrad=f"{stats['loss_grad']:.4f}",
                    bg=f"{stats['bg_mean']:.4f}",
                    dbase=f"{stats['delta_base_abs']:.4f}",
                )

            scheduler.step()
            epoch_stats = {k: v / max(steps, 1) for k, v in running.items()}
            row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], **epoch_stats}
            writer.writerow(row)
            f.flush()

            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "args": vars(args),
            }
            torch.save(ckpt, save_dir / "checkpoints" / f"epoch_{epoch:03d}.pt")
            torch.save(ckpt, save_dir / "last.pt")
            if epoch_stats["loss_total"] < best_loss:
                best_loss = epoch_stats["loss_total"]
                torch.save(ckpt, save_dir / "best.pt")

            print(
                f"[Epoch {epoch}/{args.epochs}] "
                f"loss={epoch_stats['loss_total']:.4f}, "
                f"int={epoch_stats['loss_int']:.4f}, "
                f"grad={epoch_stats['loss_grad']:.4f}, "
                f"bg={epoch_stats['bg_mean']:.5f}, "
                f"wstd={epoch_stats['std_w_vis']:.5f}, "
                f"delta_base={epoch_stats['delta_base_abs']:.5f}"
            )

    print(f"Training finished. Best checkpoint: {save_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
