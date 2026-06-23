# Mask 2D-3D: Adaptive Dual-Masked Autoencoder Network for Image-to-Point Cloud Registration

### Under Review at IEEE Transactions on Multimedia (TMM)

Official PyTorch implementation of **Mask 2D-3D: Adaptive Dual-Masked Autoencoder Network for Image-to-Point Cloud Registration (M23D)**.

M23D is a detection-free image-to-point cloud registration network that estimates the rigid transformation `[R, t]` between a 2D image and a 3D point cloud. It follows a coarse-to-fine registration pipeline and introduces an adaptive dual-masked autoencoder framework to enhance cross-modal representation learning and improve reliable 2D-3D correspondence estimation.

<p align="center">
  <img src="M23D.png" width="98%">
</p>

## Introduction

Image-to-point cloud registration aims to align a 2D image with a 3D point cloud from the same scene by estimating the rigid transformation from the point cloud coordinate system to the camera coordinate system. This task is important for 3D reconstruction, SLAM, visual localization, and robotic perception.

However, accurate image-to-point cloud registration remains challenging due to two key issues:

1. **Cross-modal representation discrepancy.**
   Images are dense and regular 2D grids, while point clouds are sparse, unordered, and irregular 3D structures. The large modality gap makes it difficult to learn consistent descriptors for reliable image-point cloud matching.

2. **Ineffective random masking for cross-modal reconstruction.**
   Masked Autoencoders have shown strong representation learning ability in both image and point cloud domains. However, standard random masking may overlook critical overlapping regions or mask irrelevant regions caused by limited camera views, reducing its effectiveness for registration.

To address these issues, we propose **M23D**, an adaptive dual-masked autoencoder network for image-to-point cloud registration. The network contains two core modules:

* **Intermodal Dual-MAE Framework (ID-MAE)**
  Introduces a unified cross-modal masked autoencoder design for both image and point cloud features. Point cloud features are reconstructed from low-resolution point representations, while image feature reconstruction is guided by point cloud features to enhance modality consistency and establish more reliable cross-modal correspondences.

* **Similarity-based RL Masking Strategy (SRLM)**
  Selects informative masked regions through cross-modal similarity initialization and reinforcement learning-based refinement. Instead of random masking, SRLM focuses on critical overlapping regions and high-value matching areas, reducing redundant masking and improving reconstruction quality.

With these designs, M23D improves cross-modal feature learning before correspondence reasoning, enhances patch-level matching reliability, and achieves strong performance on indoor RGB-D benchmarks.

## Main Contributions

* We propose **M23D**, an adaptive dual-masked autoencoder network for detection-free image-to-point cloud registration.

* We design the **Intermodal Dual-MAE Framework (ID-MAE)** to enhance cross-modal representation learning through dual masked reconstruction. The framework aligns image and point cloud features by enforcing representation consistency during feature extraction.

* We introduce point-cloud-guided image feature reconstruction, where point cloud features assist the restoration of masked image regions, helping the network learn more compatible geometric and semantic representations.

* We propose the **Similarity-based RL Masking Strategy (SRLM)**, which combines similarity-based mask initialization with reinforcement learning-driven refinement to select informative masking regions for registration.

* Extensive experiments on **RGB-D Scenes V2** and **7-Scenes** demonstrate that M23D achieves state-of-the-art performance in image-to-point cloud registration.

## Method Overview

M23D consists of four main components:

1. **Feature Extraction Backbone**

   We use ResNet-FPN to extract image features and KPFCNN to extract point cloud features. The extracted 2D and 3D features are processed by attention layers to obtain more consistent cross-modal representations.

2. **Intermodal Dual-MAE Framework**

   ID-MAE enhances both image and point cloud feature extraction through masked autoencoding during training. For point clouds, the MAE branch reconstructs point cloud structures from masked low-resolution point features. For images, the MAE branch reconstructs masked image features with the guidance of point cloud features through cross-attention.

3. **Similarity-based RL Masking Strategy**

   SRLM first computes image-to-point and point-to-image similarity maps to identify potentially overlapping and informative regions. These regions are used as the initial masking state. Then, a reinforcement learning-based refinement strategy further optimizes the mask selection according to the registration-oriented matching loss, allowing the model to focus on high-value matching regions.

4. **Coarse-to-Fine Matching and Pose Estimation**

   After obtaining modality-aligned image and point cloud features, M23D computes a coarse score map to establish patch-level correspondences. These coarse matches are further refined into dense pixel-to-point correspondences. Finally, PnP-RANSAC is applied to estimate the rigid transformation `[R, t]`.

## Results

### RGB-D Scenes V2

| Method    | Inlier Ratio | Feature Matching Recall | Registration Recall |
| --------- | -----------: | ----------------------: | ------------------: |
| 2D3D-MATR |         32.4 |                    90.8 |                56.4 |
| B2-3Dnet  |         35.1 |                    94.4 |                63.4 |
| CA-I2P    |         35.5 |                    93.6 |                63.3 |
| Flow-I2P  |         40.1 |                    93.3 |                68.4 |
| M23D      |     **43.5** |                **94.1** |            **78.0** |

On RGB-D Scenes V2, M23D improves Registration Recall by **21.6 percentage points** over 2D3D-MATR and **9.6 percentage points** over Flow-I2P.

### 7-Scenes

| Method    | Inlier Ratio | Feature Matching Recall | Registration Recall |
| --------- | -----------: | ----------------------: | ------------------: |
| 2D3D-MATR |         50.1 |                    92.1 |                75.8 |
| B2-3Dnet  |         50.9 |                    93.1 |                77.7 |
| CA-I2P    |         51.6 |                    92.4 |                79.5 |
| Flow-I2P  |         52.0 |                    91.6 |                78.4 |
| M23D      |     **53.4** |                **92.8** |            **81.3** |

On 7-Scenes, M23D achieves better overall registration performance under challenging indoor scenes with scale variations, partial overlap, and repetitive structures.

## Installation

Please use the following command for installation.

```bash
# It is recommended to create a new environment
conda create -n M23D python=3.8
conda activate M23D

# Install vision3d following https://github.com/qinzheng93/vision3d
```

The code has been tested on Python 3.8, PyTorch 1.13.1, Ubuntu 22.04, GCC 11.3 and CUDA 11.7, but it should work with other configurations.

## 7Scenes

### Data preparation

The data should be organized as follows:

```text
--data--7Scenes--metadata
              |--data--chess
                     |--fire
                     |--heads
                     |--office
                     |--pumpkin
                     |--redkitchen
                     |--stairs
```

### Training

The code for 7Scenes is in `experiments/M23D.7scenes`. Use the following command for training.

```bash
CUDA_VISIBLE_DEVICES=0 python trainval.py
```

### Testing

Use the following command for testing.

```bash
CUDA_VISIBLE_DEVICES=0 ./eval.sh EPOCH
```

`EPOCH` is the epoch id.

We also provide pretrained weights in `weights`. Use the following command to test the pretrained weights.

```bash
CUDA_VISIBLE_DEVICES=0 python test.py --checkpoint=/path/to/M23D/weights/m23d-7scenes.pth
CUDA_VISIBLE_DEVICES=0 python eval.py --test_epoch=-1
```

## RGB-D Scenes V2

### Data preparation

The data should be organized as follows:

```text
--data--RGBDScenesV2--metadata
              |--data--rgbd-scenes-v2-scene_01
                     |--...
                     |--rgbd-scenes-v2-scene_14
```

### Training

The code for RGB-D Scenes V2 is in `experiments/M23D.rgbdv2`. Use the following command for training.

```bash
CUDA_VISIBLE_DEVICES=0 python trainval.py
```

### Testing

Use the following command for testing.

```bash
CUDA_VISIBLE_DEVICES=0 ./eval.sh EPOCH
```

`EPOCH` is the epoch id.

We also provide pretrained weights in `weights`. Use the following command to test the pretrained weights.

```bash
CUDA_VISIBLE_DEVICES=0 python test.py --checkpoint=/path/to/M23D/weights/m23d-rgbdv2.pth
CUDA_VISIBLE_DEVICES=0 python eval.py --test_epoch=-1
```

## Citation

If you find this project useful in your research, please consider citing:

```bibtex
@article{cheng2026mask23d,
  title   = {Mask 2D-3D: Adaptive Dual-Masked Autoencoder Network for Image-to-Point Cloud Registration},
  author  = {Cheng, Zhixin and Deng, Jiacheng and Yin, Xiaotian and Yin, Baoqun and Zhang, Tianzhu},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026}
}
```

## Acknowledgements

**We sincerely thank the authors of 2D3D-MATR and other related image-to-point cloud registration methods for their excellent work and publicly available codebases. Our implementation is partially built upon their repositories.**
