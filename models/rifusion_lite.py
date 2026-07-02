import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1):
        super().__init__()
        p = k // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ShallowEncoder(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(in_ch, 16, 3, 1),
            ConvBlock(16, 32, 3, 1),
            ConvBlock(32, 32, 3, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RegionalIlluminationEstimator(nn.Module):
    """Regional VIS/NIR weight estimator with a deterministic reliability prior.

    A small training set with black backgrounds can make a pure learned softmax
    branch collapse to almost constant weights. This module therefore adds a
    non-trainable prior based on local brightness and local gradient reliability.
    The learned logits can still correct the prior, but the branch starts from a
    spatially adaptive solution.
    """

    def __init__(
        self,
        hidden_ch: int = 24,
        temperature: float = 1.0,
        prior_strength: float = 3.0,
        brightness_weight: float = 0.55,
        gradient_weight: float = 0.45,
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.prior_strength = float(prior_strength)
        self.brightness_weight = float(brightness_weight)
        self.gradient_weight = float(gradient_weight)
        # y_vis, nir, grad_vis, grad_nir, abs_diff, max_src, min_src
        self.conv1 = nn.Conv2d(7, 32, kernel_size=1)
        self.conv2 = nn.Conv2d(32, hidden_ch, kernel_size=1)
        self.logits = nn.Conv2d(hidden_ch, 2, kernel_size=1)

    @staticmethod
    def normalize_map(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        b = x.shape[0]
        flat = x.reshape(b, -1)
        x_min = flat.min(dim=1)[0].view(b, 1, 1, 1)
        x_max = flat.max(dim=1)[0].view(b, 1, 1, 1)
        return (x - x_min) / (x_max - x_min + eps)

    def build_prior_logits(
        self,
        y_vis: torch.Tensor,
        nir: torch.Tensor,
        grad_vis: torch.Tensor,
        grad_nir: torch.Tensor,
    ) -> torch.Tensor:
        gv = self.normalize_map(grad_vis)
        gn = self.normalize_map(grad_nir)
        rel_vis = self.brightness_weight * y_vis + self.gradient_weight * gv
        rel_nir = self.brightness_weight * nir + self.gradient_weight * gn
        prior = torch.cat([rel_vis, rel_nir], dim=1)
        return self.prior_strength * prior

    def forward(
        self,
        y_vis: torch.Tensor,
        nir: torch.Tensor,
        grad_vis: torch.Tensor,
        grad_nir: torch.Tensor,
        region_size: int = 16,
    ):
        diff = torch.abs(y_vis - nir)
        max_src = torch.maximum(y_vis, nir)
        min_src = torch.minimum(y_vis, nir)
        feat = torch.cat([y_vis, nir, grad_vis, grad_nir, diff, max_src, min_src], dim=1)

        pooled = F.avg_pool2d(
            feat,
            kernel_size=region_size,
            stride=region_size,
            padding=0,
            ceil_mode=True,
        )

        x = F.leaky_relu(self.conv1(pooled), 0.1, inplace=True)
        x = F.leaky_relu(self.conv2(x), 0.1, inplace=True)
        learned_logits = self.logits(x) / max(self.temperature, 1e-6)

        prior_logits_full = self.build_prior_logits(y_vis, nir, grad_vis, grad_nir).detach()
        prior_logits_low = F.avg_pool2d(
            prior_logits_full,
            kernel_size=region_size,
            stride=region_size,
            padding=0,
            ceil_mode=True,
        )
        logits = learned_logits + prior_logits_low
        w_low = torch.softmax(logits, dim=1)

        w_full = F.interpolate(
            w_low,
            size=y_vis.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        w_full = w_full / (w_full.sum(dim=1, keepdim=True) + 1e-6)

        w_prior_full = torch.softmax(prior_logits_full, dim=1)
        return w_full, w_low, w_prior_full


class FusionResidualDecoder(nn.Module):
    """Predict a bounded residual around a robust source-preserving base."""

    def __init__(self, in_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(in_ch, 64, 3, 1),
            ConvBlock(64, 32, 3, 1),
            nn.Conv2d(32, 1, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(x))


class RIFusionLite(nn.Module):
    """VIS/NIR fusion model for black-background spacecraft scenes.

    V2 changes:
    1. Per-image black-level correction removes the 7-10 DN background floor.
    2. VIS/NIR weights combine learned logits with a brightness/gradient prior.
    3. The decoder residual is stronger, but gated by foreground and edges.
    4. A small deterministic high-frequency detail term keeps the output from
       becoming numerically identical to the safe base.
    """

    def __init__(
        self,
        alpha_diff: float = 0.18,
        residual_scale: float = 0.14,
        detail_scale: float = 0.035,
        weight_temperature: float = 1.0,
        weight_prior_strength: float = 3.0,
        black_correct: bool = True,
        black_percentile: float = 1.0,
        white_percentile: float = 99.9,
    ):
        super().__init__()
        self.vis_encoder = ShallowEncoder(in_ch=1)
        self.nir_encoder = ShallowEncoder(in_ch=1)
        self.weight_estimator = RegionalIlluminationEstimator(
            hidden_ch=24,
            temperature=weight_temperature,
            prior_strength=weight_prior_strength,
        )
        self.decoder = FusionResidualDecoder(in_ch=96)
        self.alpha_diff = float(alpha_diff)
        self.residual_scale = float(residual_scale)
        self.detail_scale = float(detail_scale)
        self.black_correct = bool(black_correct)
        self.black_percentile = float(black_percentile)
        self.white_percentile = float(white_percentile)

    @staticmethod
    def sobel_grad(x: torch.Tensor) -> torch.Tensor:
        device = x.device
        dtype = x.dtype
        kx = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
            dtype=dtype,
            device=device,
        ).view(1, 1, 3, 3)
        ky = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
            dtype=dtype,
            device=device,
        ).view(1, 1, 3, 3)
        gx = F.conv2d(x, kx, padding=1)
        gy = F.conv2d(x, ky, padding=1)
        return torch.abs(gx) + torch.abs(gy)

    @staticmethod
    def normalize_map(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        b = x.shape[0]
        flat = x.reshape(b, -1)
        x_min = flat.min(dim=1)[0].view(b, 1, 1, 1)
        x_max = flat.max(dim=1)[0].view(b, 1, 1, 1)
        return (x - x_min) / (x_max - x_min + eps)

    def robust_luminance(self, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        if not self.black_correct:
            return x.clamp(0, 1)
        b = x.shape[0]
        flat = x.reshape(b, -1)
        q_low = torch.quantile(flat, self.black_percentile / 100.0, dim=1).view(b, 1, 1, 1)
        q_high = torch.quantile(flat, self.white_percentile / 100.0, dim=1).view(b, 1, 1, 1)
        return ((x - q_low) / (q_high - q_low + eps)).clamp(0, 1)

    @staticmethod
    def highpass(x: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
        pad = kernel_size // 2
        blur = F.avg_pool2d(x, kernel_size, stride=1, padding=pad)
        return x - blur

    def fixed_source_base(
        self,
        y_vis: torch.Tensor,
        nir: torch.Tensor,
        w_vis: torch.Tensor,
        w_nir: torch.Tensor,
    ) -> torch.Tensor:
        max_y = torch.maximum(y_vis, nir)
        avg_y = 0.5 * (y_vis + nir)
        weight_y = w_vis * y_vis + w_nir * nir
        # Max-source term prevents dark collapse; weight term keeps local modality selection.
        return (0.62 * max_y + 0.28 * weight_y + 0.10 * avg_y).clamp(0, 1)

    def forward(self, y_vis: torch.Tensor, nir: torch.Tensor, region_size: int = 16):
        y_vis_raw = y_vis
        nir_raw = nir
        y_vis = self.robust_luminance(y_vis)
        nir = self.robust_luminance(nir)

        grad_vis = self.sobel_grad(y_vis)
        grad_nir = self.sobel_grad(nir)

        weight_full, weight_low, weight_prior = self.weight_estimator(
            y_vis, nir, grad_vis, grad_nir, region_size=region_size
        )
        w_vis = weight_full[:, 0:1]
        w_nir = weight_full[:, 1:2]
        w_prior_vis = weight_prior[:, 0:1]
        w_prior_nir = weight_prior[:, 1:2]

        f_vis = self.vis_encoder(y_vis)
        f_nir = self.nir_encoder(nir)

        w_vis_feat = F.interpolate(w_vis, size=f_vis.shape[-2:], mode="bilinear", align_corners=False)
        w_nir_feat = F.interpolate(w_nir, size=f_nir.shape[-2:], mode="bilinear", align_corners=False)

        weighted_feat = w_vis_feat * f_vis + w_nir_feat * f_nir
        diff_feat = self.alpha_diff * torch.abs(f_vis - f_nir)
        sum_feat = 0.5 * (f_vis + f_nir)
        fused_feat = torch.cat([weighted_feat, diff_feat, sum_feat], dim=1)

        base_y = self.fixed_source_base(y_vis, nir, w_vis, w_nir)
        residual = self.decoder(fused_feat)

        max_src = torch.maximum(y_vis, nir)
        grad_gate = self.normalize_map(torch.maximum(grad_vis, grad_nir))
        fg_gate = torch.sigmoid((max_src - 0.025) * 55.0)
        src_gate = torch.clamp(0.10 + 0.90 * torch.clamp(0.70 * fg_gate + 0.55 * grad_gate, 0.0, 1.0), 0.0, 1.0)

        detail_prior = self.highpass(max_src, kernel_size=5)
        fused_y = (
            base_y
            + self.residual_scale * src_gate * residual
            + self.detail_scale * src_gate * detail_prior
        ).clamp(0, 1)

        aux = {
            "w_vis": w_vis,
            "w_nir": w_nir,
            "w_low": weight_low,
            "w_prior_vis": w_prior_vis,
            "w_prior_nir": w_prior_nir,
            "grad_vis": grad_vis,
            "grad_nir": grad_nir,
            "base_y": base_y,
            "residual": residual,
            "detail_prior": detail_prior,
            "src_gate": src_gate,
            "y_vis_corr": y_vis,
            "nir_corr": nir,
            "y_vis_raw": y_vis_raw,
            "nir_raw": nir_raw,
        }
        return fused_y, aux
