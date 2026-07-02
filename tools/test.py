import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import PairedSpaceFullDataset
from models.rifusion_lite import RIFusionLite
from utils.image_ops import ensure_dir, rgb_to_ycbcr, ycbcr_to_rgb, save_gray_tensor_image, save_rgb_tensor_image, robust_normalize_tensor


def parse_args():
    parser = argparse.ArgumentParser(description="Test RIFusion-Lite on spacecraft VIS/NIR data")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test_vis_dir", type=str, default="test_data/vi")
    parser.add_argument("--test_nir_dir", type=str, default="test_data/ir")
    parser.add_argument("--out_dir", type=str, default="outputs/my_space_fused")
    parser.add_argument("--region_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_debug", action="store_true")
    parser.add_argument("--auto_contrast_debug", action="store_true")
    parser.add_argument("--mode", type=str, default="model", choices=["model", "max", "avg"], help="Use max/avg as diagnostic baselines.")
    parser.add_argument("--save_post", action="store_true", help="Also save post-processed luminance/RGB for presentation.")
    parser.add_argument("--post_gamma", type=float, default=1.0)
    parser.add_argument("--post_bg_cut", type=float, default=0.0)
    return parser.parse_args()


def load_model(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    ckpt_args = ckpt.get("args", {})
    model = RIFusionLite(
        alpha_diff=ckpt_args.get("alpha_diff", 0.18),
        residual_scale=ckpt_args.get("residual_scale", 0.14),
        detail_scale=ckpt_args.get("detail_scale", 0.035),
        weight_temperature=ckpt_args.get("weight_temperature", 1.0),
        weight_prior_strength=ckpt_args.get("weight_prior_strength", 3.0),
        black_correct=not ckpt_args.get("disable_black_correct", False),
        black_percentile=ckpt_args.get("black_percentile", 1.0),
        white_percentile=ckpt_args.get("white_percentile", 99.9),
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model


def tensor_stats(t: torch.Tensor):
    flat = t.detach().reshape(-1)
    qs = torch.quantile(flat, torch.tensor([0.01, 0.05, 0.50, 0.95, 0.99], device=flat.device))
    return {
        "min": float(flat.min()),
        "max": float(flat.max()),
        "mean": float(flat.mean()),
        "p01": float(qs[0]),
        "p05": float(qs[1]),
        "p50": float(qs[2]),
        "p95": float(qs[3]),
        "p99": float(qs[4]),
    }


def post_process_y(y: torch.Tensor, bg_cut: float = 0.0, gamma: float = 1.0) -> torch.Tensor:
    out = y
    if bg_cut > 0:
        out = torch.relu(out - bg_cut) / max(1.0 - bg_cut, 1e-6)
    if gamma > 0 and abs(gamma - 1.0) > 1e-6:
        out = torch.clamp(out, 0, 1).pow(gamma)
    return out.clamp(0, 1)


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = PairedSpaceFullDataset(args.test_vis_dir, args.test_nir_dir)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    model = None if args.mode != "model" else load_model(args.checkpoint, device)

    out_dir = Path(args.out_dir)
    dirs = {
        "fused_y": out_dir / "fused_y",
        "fused_rgb": out_dir / "fused_rgb",
        "weight_vis": out_dir / "weight_vis",
        "weight_nir": out_dir / "weight_nir",
        "base_y": out_dir / "base_y",
        "input_y_vis_corr": out_dir / "input_y_vis_corr",
        "input_nir_corr": out_dir / "input_nir_corr",
    }
    if args.save_debug:
        dirs.update({
            "input_y_vis_raw": out_dir / "input_y_vis_raw",
            "input_nir_raw": out_dir / "input_nir_raw",
            "residual": out_dir / "residual_auto",
            "detail_prior": out_dir / "detail_prior_auto",
            "src_gate": out_dir / "src_gate",
            "weight_prior_vis": out_dir / "weight_prior_vis",
            "weight_prior_nir": out_dir / "weight_prior_nir",
        })
    if args.save_post:
        dirs.update({
            "fused_y_post": out_dir / "fused_y_post",
            "fused_rgb_post": out_dir / "fused_rgb_post",
        })
    for d in dirs.values():
        ensure_dir(str(d))

    stats_csv = out_dir / "debug_stats.csv"
    fields = [
        "name",
        "y_vis_raw_min", "y_vis_raw_max", "y_vis_raw_mean", "y_vis_raw_p01", "y_vis_raw_p50", "y_vis_raw_p99",
        "nir_raw_min", "nir_raw_max", "nir_raw_mean", "nir_raw_p01", "nir_raw_p50", "nir_raw_p99",
        "y_vis_corr_min", "y_vis_corr_max", "y_vis_corr_mean", "y_vis_corr_p01", "y_vis_corr_p50", "y_vis_corr_p99",
        "nir_corr_min", "nir_corr_max", "nir_corr_mean", "nir_corr_p01", "nir_corr_p50", "nir_corr_p99",
        "fused_y_min", "fused_y_max", "fused_y_mean", "fused_y_p01", "fused_y_p05", "fused_y_p50", "fused_y_p95", "fused_y_p99",
        "rgb_min", "rgb_max", "rgb_mean", "rgb_p01", "rgb_p50", "rgb_p99",
        "w_vis_mean", "w_vis_std", "w_nir_mean", "w_nir_std",
        "w_prior_vis_mean", "w_prior_vis_std", "w_prior_nir_mean", "w_prior_nir_std",
        "base_y_mean", "base_y_max", "delta_base_abs_mean",
        "bg_mean", "fg_mean", "sat_ratio", "residual_abs_mean", "detail_abs_mean",
    ]

    with open(stats_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for batch in tqdm(loader, desc="Testing"):
            vis = batch["vis"].to(device, non_blocking=True)
            nir = batch["nir"].to(device, non_blocking=True)
            name = batch["name"][0]

            y_vis, cb, cr = rgb_to_ycbcr(vis)
            if args.mode == "max":
                y_corr = robust_normalize_tensor(y_vis)
                n_corr = robust_normalize_tensor(nir)
                fused_y = torch.maximum(y_corr, n_corr)
                aux = {
                    "w_vis": torch.ones_like(y_vis) * 0.5,
                    "w_nir": torch.ones_like(nir) * 0.5,
                    "w_prior_vis": torch.ones_like(y_vis) * 0.5,
                    "w_prior_nir": torch.ones_like(nir) * 0.5,
                    "base_y": fused_y,
                    "residual": torch.zeros_like(fused_y),
                    "detail_prior": torch.zeros_like(fused_y),
                    "src_gate": torch.ones_like(fused_y),
                    "y_vis_corr": y_corr,
                    "nir_corr": n_corr,
                }
            elif args.mode == "avg":
                y_corr = robust_normalize_tensor(y_vis)
                n_corr = robust_normalize_tensor(nir)
                fused_y = 0.5 * (y_corr + n_corr)
                aux = {
                    "w_vis": torch.ones_like(y_vis) * 0.5,
                    "w_nir": torch.ones_like(nir) * 0.5,
                    "w_prior_vis": torch.ones_like(y_vis) * 0.5,
                    "w_prior_nir": torch.ones_like(nir) * 0.5,
                    "base_y": fused_y,
                    "residual": torch.zeros_like(fused_y),
                    "detail_prior": torch.zeros_like(fused_y),
                    "src_gate": torch.ones_like(fused_y),
                    "y_vis_corr": y_corr,
                    "nir_corr": n_corr,
                }
            else:
                fused_y, aux = model(y_vis, nir, region_size=args.region_size)

            fused_rgb = ycbcr_to_rgb(fused_y, cb, cr)
            y_post = post_process_y(fused_y, bg_cut=args.post_bg_cut, gamma=args.post_gamma)
            rgb_post = ycbcr_to_rgb(y_post, cb, cr)

            y_cpu = fused_y[0].cpu()
            rgb_cpu = fused_rgb[0].cpu()
            w_vis_cpu = aux["w_vis"][0].cpu()
            w_nir_cpu = aux["w_nir"][0].cpu()
            w_prior_vis_cpu = aux["w_prior_vis"][0].cpu()
            w_prior_nir_cpu = aux["w_prior_nir"][0].cpu()
            base_cpu = aux["base_y"][0].cpu()
            y_corr_cpu = aux["y_vis_corr"][0].cpu()
            n_corr_cpu = aux["nir_corr"][0].cpu()

            save_gray_tensor_image(y_cpu, str(dirs["fused_y"] / name))
            save_rgb_tensor_image(rgb_cpu, str(dirs["fused_rgb"] / name))
            save_gray_tensor_image(w_vis_cpu, str(dirs["weight_vis"] / name))
            save_gray_tensor_image(w_nir_cpu, str(dirs["weight_nir"] / name))
            save_gray_tensor_image(base_cpu, str(dirs["base_y"] / name))
            save_gray_tensor_image(y_corr_cpu, str(dirs["input_y_vis_corr"] / name))
            save_gray_tensor_image(n_corr_cpu, str(dirs["input_nir_corr"] / name))

            if args.save_debug:
                save_gray_tensor_image(y_vis[0].cpu(), str(dirs["input_y_vis_raw"] / name))
                save_gray_tensor_image(nir[0].cpu(), str(dirs["input_nir_raw"] / name))
                save_gray_tensor_image(aux["residual"][0].cpu(), str(dirs["residual"] / name), auto_contrast=True)
                save_gray_tensor_image(aux["detail_prior"][0].cpu(), str(dirs["detail_prior"] / name), auto_contrast=True)
                save_gray_tensor_image(aux["src_gate"][0].cpu(), str(dirs["src_gate"] / name), auto_contrast=args.auto_contrast_debug)
                save_gray_tensor_image(w_prior_vis_cpu, str(dirs["weight_prior_vis"] / name))
                save_gray_tensor_image(w_prior_nir_cpu, str(dirs["weight_prior_nir"] / name))

            if args.save_post:
                save_gray_tensor_image(y_post[0].cpu(), str(dirs["fused_y_post"] / name))
                save_rgb_tensor_image(rgb_post[0].cpu(), str(dirs["fused_rgb_post"] / name))

            st_yv_raw = tensor_stats(y_vis)
            st_n_raw = tensor_stats(nir)
            st_yv_corr = tensor_stats(aux["y_vis_corr"])
            st_n_corr = tensor_stats(aux["nir_corr"])
            st_fy = tensor_stats(fused_y)
            st_rgb = tensor_stats(fused_rgb)

            src_max_corr = torch.maximum(aux["y_vis_corr"], aux["nir_corr"])
            bg_mask = (src_max_corr < 0.015).float()
            fg_mask = (src_max_corr > 0.05).float()
            bg_mean = (bg_mask * fused_y).sum() / (bg_mask.sum() + 1e-6) if bg_mask.sum() > 1 else fused_y.new_tensor(0.0)
            fg_mean = (fg_mask * fused_y).sum() / (fg_mask.sum() + 1e-6) if fg_mask.sum() > 1 else fused_y.new_tensor(0.0)

            writer.writerow({
                "name": name,
                "y_vis_raw_min": st_yv_raw["min"], "y_vis_raw_max": st_yv_raw["max"], "y_vis_raw_mean": st_yv_raw["mean"], "y_vis_raw_p01": st_yv_raw["p01"], "y_vis_raw_p50": st_yv_raw["p50"], "y_vis_raw_p99": st_yv_raw["p99"],
                "nir_raw_min": st_n_raw["min"], "nir_raw_max": st_n_raw["max"], "nir_raw_mean": st_n_raw["mean"], "nir_raw_p01": st_n_raw["p01"], "nir_raw_p50": st_n_raw["p50"], "nir_raw_p99": st_n_raw["p99"],
                "y_vis_corr_min": st_yv_corr["min"], "y_vis_corr_max": st_yv_corr["max"], "y_vis_corr_mean": st_yv_corr["mean"], "y_vis_corr_p01": st_yv_corr["p01"], "y_vis_corr_p50": st_yv_corr["p50"], "y_vis_corr_p99": st_yv_corr["p99"],
                "nir_corr_min": st_n_corr["min"], "nir_corr_max": st_n_corr["max"], "nir_corr_mean": st_n_corr["mean"], "nir_corr_p01": st_n_corr["p01"], "nir_corr_p50": st_n_corr["p50"], "nir_corr_p99": st_n_corr["p99"],
                "fused_y_min": st_fy["min"], "fused_y_max": st_fy["max"], "fused_y_mean": st_fy["mean"], "fused_y_p01": st_fy["p01"], "fused_y_p05": st_fy["p05"], "fused_y_p50": st_fy["p50"], "fused_y_p95": st_fy["p95"], "fused_y_p99": st_fy["p99"],
                "rgb_min": st_rgb["min"], "rgb_max": st_rgb["max"], "rgb_mean": st_rgb["mean"], "rgb_p01": st_rgb["p01"], "rgb_p50": st_rgb["p50"], "rgb_p99": st_rgb["p99"],
                "w_vis_mean": float(w_vis_cpu.mean()), "w_vis_std": float(w_vis_cpu.std()), "w_nir_mean": float(w_nir_cpu.mean()), "w_nir_std": float(w_nir_cpu.std()),
                "w_prior_vis_mean": float(w_prior_vis_cpu.mean()), "w_prior_vis_std": float(w_prior_vis_cpu.std()), "w_prior_nir_mean": float(w_prior_nir_cpu.mean()), "w_prior_nir_std": float(w_prior_nir_cpu.std()),
                "base_y_mean": float(base_cpu.mean()), "base_y_max": float(base_cpu.max()), "delta_base_abs_mean": float(torch.abs(fused_y - aux["base_y"]).mean()),
                "bg_mean": float(bg_mean), "fg_mean": float(fg_mean), "sat_ratio": float((fused_y > 0.985).float().mean()),
                "residual_abs_mean": float(torch.abs(aux["residual"]).mean()), "detail_abs_mean": float(torch.abs(aux["detail_prior"]).mean()),
            })
            f.flush()

    print(f"Saved results to: {out_dir}")
    print(f"Saved stats to: {stats_csv}")


if __name__ == "__main__":
    main()
