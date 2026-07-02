\# RIFusion-Lite



Official PyTorch implementation of \*\*RIFusion-Lite\*\*, a lightweight visible-near-infrared (Vis–NIR) image fusion framework for optical space-target remote sensing under complex illumination.



> Manuscript status: under review.  

> The citation information will be updated after the paper is accepted.



\## Overview



Optical remote sensing of noncooperative space targets is often affected by visible-channel saturation, shadow, and nonuniform illumination. These degradations reduce the observability of spacecraft contours, solar-panel edges, and local structural junctions.



\*\*RIFusion-Lite\*\* addresses this problem by adaptively fusing visible and near-infrared images using regional modality reliability estimation and foreground-edge gated residual reconstruction. The framework is designed to preserve rigid target structures while suppressing false enhancement in dark background regions.



\## Main Features



\- Lightweight Vis–NIR fusion framework for space-target remote sensing.

\- Regional modality reliability estimation using intensity, gradient, and inter-channel difference cues.

\- Shared shallow encoder for compact feature extraction.

\- Foreground-edge gated residual reconstruction for spacecraft body, solar-panel edges, and local rigid junctions.

\- Task-oriented evaluation using ORB feature matching and RANSAC verification.

\- Suitable for resource-limited space-target sensing scenarios.



\## Framework



The overall framework consists of four main stages:



1\. \*\*Input preprocessing\*\*

&#x20;  - Visible luminance extraction

&#x20;  - NIR normalization

&#x20;  - Percentile-based intensity normalization

&#x20;  - Sobel-gradient computation



2\. \*\*Regional reliability estimation\*\*

&#x20;  - Regional pooling

&#x20;  - Lightweight convolutional weight prediction

&#x20;  - Prior-guided softmax reliability weighting



3\. \*\*Feature fusion\*\*

&#x20;  - Shared shallow encoder

&#x20;  - Weight-guided feature fusion

&#x20;  - Complementary feature aggregation



4\. \*\*Residual reconstruction\*\*

&#x20;  - Foreground-edge gate generation

&#x20;  - Gated residual prediction

&#x20;  - Source-preserving base reconstruction



\## Repository Structure



```text

RIFusion-Lite/

├── configs/                 # Configuration files

├── datasets/                # Dataset loading and preprocessing

├── models/                  # Network architecture

├── losses/                  # Unsupervised fusion losses

├── tools/                   # Training, inference, and evaluation scripts

├── scripts/                 # Example running scripts

├── data/                    # Sample data or data preparation instructions

├── checkpoints/             # Pretrained model instructions

├── results/                 # Example fusion results

└── docs/                    # Figures and documentation

