# Detection-Driven Low-Light Enhancement with a Frozen Detector

**Zihan Ruan** · Self-defined project, ENGR 501 (Deep and Reinforcement Learning for Engineers), UBC Okanagan, 2026 Winter Term 1

[**Project report (PDF, IEEE format)**](ENGR_501_Project_Report_in_IEEE-2.pdf) ·
[**Slides**](Detection-Driven%20Low-Light%20Enhancement%20with%20a%20Frozen%20Detector.pptx) ·
[**Pretrained weights (Hugging Face)**](https://huggingface.co/BobRuan174/llie-frozen-detector) ·
[**Detailed experiment log (Chinese)**](docs/experiment_log_zh.md) ·
[**License: MIT**](LICENSE)

## Contents

- [Overview](#overview): objective, approach, key findings
- [Results at a glance](#results-at-a-glance)
- [1. Problem](#1-problem)
- [2. Setting and data](#2-setting-and-data)
- [3. Models and method](#3-models-and-method)
- [4. Evaluation protocol](#4-evaluation-protocol)
- [5. Detailed results](#5-detailed-results)
- [6. Limitations](#6-limitations)
- [7. How the project got here](#7-how-the-project-got-here)
- [Installation](#installation) · [Data and weights](#data-and-weights) · [Usage](#usage) ·
  [Where each number comes from](#where-each-number-comes-from) · [Repository structure](#repository-structure) ·
  [References](#references)

## Overview

**Objective.** An object detector trained on normal daytime images loses much of its accuracy at night. The goal of this
project is to recover that accuracy **without retraining the detector and without any bounding-box labels for dark
images**, by putting a low-light enhancement network in front of the detector and training only that network.

**Approach.** We fine-tune the low-light enhancement network HVI-CIDNet (CVPR 2025) on paired dark and normal-light
images. Besides the usual image loss, we use a *frozen* COCO-pretrained YOLO11s as part of the loss: the enhanced image
and the paired normal-light image are both passed through the detector, and the enhancer is trained to make the
detector's internal features for the two images match. The detector is never updated, and the exact same detector file
is used at test time.

**Key findings** (LIS test set, 669 image pairs, frozen YOLO11s, mAP50):

1. **Better-looking is not better for detection.** The detector scores 0.719 on normal-light images and 0.411 on dark
   ones. The off-the-shelf enhancer with the highest PSNR (17.52 dB) *lowers* mAP50 to 0.355, and gamma correction lowers
   it to 0.219.
2. **Our enhancer reaches 0.625**, recovering about **70%** of the accuracy lost in the dark (0.411 → 0.625).
3. **Most of the gain comes from fine-tuning on the target data**; the detector-feature loss adds a further
   **+0.031 mAP50** (95% CI [+0.021, +0.043]) over the same fine-tuning without it, while mean PSNR stays at 21.45 dB
   for both. Image metrics cannot see this improvement.
4. **The gain is not specific to the detector used in training.** Two detectors never used in training (YOLOv8s and
   the transformer-based RT-DETR-L) rank the methods in the same order, and λ = 10 beats λ = 0 for both
   (+0.038 and +0.028 mAP50; both 95% CIs exclude zero).
5. **Compared with a dedicated low-light detector (YOLA, NeurIPS 2024)**, our method is better than YOLA's official
   weights (0.628 vs. at most 0.570 on the 7 shared classes). YOLA retrained on LIS *with box labels* is better (0.719
   vs. 0.625 on all 8 classes), but it changes the detector and needs box labels; ours keeps the original detector and
   uses no labels.

Each setting was trained once and λ was chosen on the test set, so these results are exploratory (see
[Limitations](#6-limitations)).

## Results at a glance

All examples are from the LIS test set, which was not used for training.

### Enhancement: input, output and ground truth

![Input, output and ground truth on five LIS test scenes](docs/figures/lis_input_output_gt.jpg)
<sub>Left: the dark input as captured (short exposure, not brightened). Middle: the output of our enhancer (λ = 10).
Right: the ground truth, a long-exposure image of the same scene taken from the same tripod position. PSNR is measured
against the ground truth. The five scenes were picked for variety (bus, classroom, bicycles, motorbikes, outdoor
furniture) from 30 evenly spaced test images, without looking at the results.</sub>

### Detection: what the frozen detector finds

![Detection results of the frozen YOLO11s on six LIS test scenes](docs/figures/lis_examples.jpg)
<sub>The same detector (COCO-pretrained YOLO11s, never trained here) on each version of the image. Green: ground-truth
boxes; red: detections (confidence ≥ 0.25). "found k / n": k of the n labelled objects are matched by a detection
(IoU ≥ 0.5). Rows 1–5 are among the test images where our loss helps most compared with image-only fine-tuning. The
last row is a failure case: across all 669 test images, ours finds more objects than image-only fine-tuning on 113
images, the same number on 517, and fewer on 39 (like this one).</sub>

### Detection accuracy over the whole test set

![mAP50 of the frozen YOLO11s for each input on the LIS test set](docs/figures/lis_map50.png)

## 1. Problem

Low-light enhancement networks are trained to make a dark image *look like* its normal-light version, and they are
scored with image metrics such as PSNR. A natural plan is to put one in front of a detector at night. On LIS this often
makes detection **worse**:

| Input to the frozen YOLO11s | PSNR ↑ | mAP50 ↑ |
|---|---|---|
| Dark image, no enhancement | 13.73 | **0.411** |
| Dark + gamma correction | 15.24 | 0.219 |
| Dark + HVI-CIDNet, official `generalization.pth` | **17.52** | 0.355 |
| Dark + HVI-CIDNet, official `LOLv2_real/w_perc.pth` | 15.72 | 0.466 |

The method with the highest PSNR detects worse than doing nothing. Gamma correction is the extreme case: at confidence
≥ 0.25 its precision rises slightly (0.745 → 0.776) but recall falls from 0.399 to 0.202, so the detector finds about
half as many objects as on the untouched dark image. A likely reason: LIS images are extremely dark (mean
brightness about 7/255), so brightening them also amplifies noise and shifts colours, and a detector trained on clean
COCO images is sensitive to those artefacts. Either way, image quality and detection accuracy are different targets.

## 2. Setting and data

**Engineering constraint.** A system already has one detector that works in daylight, and we do not want to retrain or
replace it for night-time. Therefore:

- The detector is **COCO-pretrained YOLO11s, frozen**. Its weights are never updated.
- Only the enhancer (HVI-CIDNet) is trained.
- Training uses **pairs of dark and normal-light images of the same scene** and **no bounding boxes**. Boxes are used
  only to evaluate.

**Dataset: LIS** (Low-light Instance Segmentation, Chen et al., IJCV 2023). Each scene is photographed from a tripod
twice: once with a short exposure (the dark image) and once with a long exposure (the normal-light image), so the pair
is pixel-aligned. Images are 1200 × 800 RGB. We use the official split:

| Split | Pairs | Boxes | Used for |
|---|---|---|---|
| Train | 1,561 | 7,455 | training the enhancer (images only, boxes unused) |
| Test | 669 | 2,934 | all reported results |

The 8 classes (bicycle, car, motorbike, bus, bottle, chair, dining table, TV monitor) are all COCO classes, so the
COCO-pretrained detector can be evaluated on them directly. The class names in the official LIS annotation file are in
the wrong order; the scripts correct them (`NAME_FIX` in [`scripts/run_pipeline_lis.py`](scripts/run_pipeline_lis.py)),
verified with [`scripts/check_lis_classes.py`](scripts/check_lis_classes.py).

## 3. Models and method

### Models

| Model | Role | Parameters | Trained here? |
|---|---|---|---|
| HVI-CIDNet (Yan et al., CVPR 2025) | the enhancer | 1.98 M | **yes**, fine-tuned from official `LOLv2_real/w_perc.pth` |
| YOLO11s (Ultralytics, 2024), COCO-pretrained | detector used in the loss and for evaluation | 9.46 M | no (frozen) |
| YOLOv8s (Ultralytics, 2023), COCO-pretrained | second detector, evaluation only | 11.17 M | no |
| RT-DETR-L (Zhao et al., CVPR 2024), COCO-pretrained | transformer detector, evaluation only | 32.97 M | no |
| YOLA with TOOD / YOLOv3 (Hong et al., NeurIPS 2024) | dedicated low-light detector, baseline | – | official weights; one copy fine-tuned on LIS for comparison |

**HVI-CIDNet** is a small convolutional network for low-light enhancement. It converts the sRGB input into the HVI
colour space proposed in the same paper (a hue–saturation plane plus an intensity channel, with a learnable function
that suppresses colour noise in dark regions), processes the colour plane and the intensity channel in two U-Net-style
branches that exchange information through *Lighten Cross-Attention* blocks, and converts the result back to sRGB.

**YOLO11s** is a one-stage CNN detector. Its neck produces three feature maps at strides 8, 16 and 32 (P3/P4/P5, layers
16, 19 and 22 of the model), and the detection head predicts boxes from these three maps. These are the features we
compare.

### Training loss

If the goal is "the detector should see the dark image the way it sees the normal-light image", we can measure that
directly with the detector itself:

![Training and inference with a frozen YOLO11s detector](docs/figures/framework.png)

<sub>(a) Training: the enhanced image and the paired normal-light image go through the same frozen YOLO11s backbone and
neck (shared weights). The mean absolute errors at P3, P4 and P5 are averaged and multiplied by λ; the reference
features are detached, and only HVI-CIDNet is updated. (b) Inference: YOLO11s runs its full detection pipeline on the
enhanced image; no normal-light reference is needed. Editable source:
[`docs/figures/framework.drawio.svg`](docs/figures/framework.drawio.svg) (draw.io).</sub>

Notation: $x$ is the dark image, $y$ its normal-light pair, $E_\theta$ the enhancer and $E_\theta(x)$ the enhanced
image; $\phi_\ell$ is the frozen detector's feature map at level $\ell$, one of P3, P4 and P5.

```math
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{img}}\big(E_\theta(x),\, y\big) + \lambda \cdot \frac{1}{3}\sum_{\ell \in \{P3,\,P4,\,P5\}} \mathrm{MAE}\Big(\phi_\ell\big(\mathrm{clip}(E_\theta(x), 0, 1)\big),\ \mathrm{sg}\big[\phi_\ell(y)\big]\Big)
```

- **Image loss** $\mathcal{L}_{\text{img}}$: the official HVI-CIDNet loss, computed with equal weight in RGB and in HVI
  space, each as L1 + 0.5 · SSIM loss + 50 · edge (Laplacian-residual) loss + 0.01 · VGG-19 perceptual loss. It
  keeps the output looking like a natural image.
- **Feature loss**: mean absolute difference between the detector's P3/P4/P5 features of the enhanced image (clipped to
  [0, 1]) and of the normal-light image. Each level is averaged over its own channels and positions first, so the three
  levels have equal weight. The detection head is not run during training. The reference features are computed
  without gradients (sg = stop-gradient); gradients from the enhanced branch flow *through* the frozen detector back
  into the enhancer, and the detector's own weights are never updated. With λ = 0 the detector is not run at all.
- **Why features and not a detection loss:** a detection loss needs ground-truth boxes. Matching features only needs
  the normal-light image, which plays the role of the "answer key".
- **λ** sets the balance. λ = 0 is the control: identical fine-tuning with the image loss only. We trained λ = 0, 1
  and 10.

**Training settings** (identical for all λ): random 256 × 256 crops taken at the same position in both images, random
horizontal and vertical flips (the same transform for both images); batch size 2; Adam, learning rate 1e-4 with cosine
decay to 1e-6; 50 epochs × 780 updates = 39,000 updates; seed 0. All HVI-CIDNet parameters are trained, including the
learnable HVI transform; YOLO11s and VGG-19 stay fixed. The final epoch is used; no checkpoint was selected on the test
set. One run takes 2.8 to 3.2 hours on a 6 GB RTX 3060 Laptop GPU (PyTorch 2.0.1, CUDA 11.8, Ultralytics 8.3.40).
Implementation: [`scripts/train_lis.py`](scripts/train_lis.py).

### Related work, in one paragraph

Joint image-processing + detection methods such as IA-YOLO and YOLA adapt the *detector* to low light and train it with
box labels. LIME-Eval uses a pretrained detector to *evaluate* enhancement without labels; FoCo and DBDiff feed
feedback from pretrained models into the enhancement objective (feature-distribution alignment, detector
pseudo-labels). Chen et al.'s disturbance-suppression loss on LIS matches features of clean and noisy images, but
updates the segmentation network. Here the feature matching is applied to the *enhancer* while the detector stays fixed,
and the paired LIS exposures give the reference features directly, with no pseudo-labels or boxes.

## 4. Evaluation protocol

- **Detection:** each input (dark, enhanced, or normal-light) is given to the detector at input size 1280 with
  confidence threshold 0.001, keeping only the 8 LIS classes. AP50 is computed per class (IoU ≥ 0.5, greedy matching by
  confidence, all-point interpolated precision–recall curve) and averaged over the 8 classes to give **mAP50**. This is
  our own implementation ([`evaluate()` in `scripts/run_pipeline_darkdriving.py`](scripts/run_pipeline_darkdriving.py)),
  identical for every method. **Precision and recall** are reported at confidence ≥ 0.25, pooled over all classes
  (micro-averaged). YOLOv8s and RT-DETR-L use the same settings.
- **Image quality:** PSNR and SSIM of each output against its paired normal-light image, using the official
  HVI-CIDNet `measure.py` functions, *without* rescaling the output to the reference's mean brightness.
- **Gamma baseline:** adaptive gamma, with the exponent chosen per image so that the mean normalised RGB intensity
  becomes 0.4 (exponent capped at 1).
- **YOLA baseline:** evaluated on the dark images at its default input size of 608 (the ExDark TOOD model also at
  1280). The official ExDark weights have no TV-monitor class, so comparisons with them use the 7 shared classes.
- **Confidence intervals:** paired bootstrap over the 669 test images (2,000 resamples), implemented in
  [`scripts/eval_lis_robustness.py`](scripts/eval_lis_robustness.py).

## 5. Detailed results

### Does it help?

| Input to the frozen YOLO11s | PSNR | SSIM | Precision | Recall | mAP50 |
|---|---|---|---|---|---|
| Normal-light image (upper bound) | – | – | 0.700 | 0.729 | 0.719 |
| Dark image (lower bound) | 13.73 | 0.142 | 0.745 | 0.399 | 0.411 |
| Dark + gamma correction | 15.24 | 0.278 | 0.776 | 0.202 | 0.219 |
| Dark + HVI-CIDNet, official `generalization.pth` | 17.52 | 0.306 | 0.733 | 0.324 | 0.355 |
| Dark + HVI-CIDNet, official `LOLv2_real/w_perc.pth` | 15.72 | 0.353 | 0.712 | 0.458 | 0.466 |
| Dark + fine-tuned, image loss only (λ = 0) | 21.45 | **0.525** | 0.712 | 0.581 | 0.594 |
| Dark + fine-tuned, λ = 1 | **21.50** | 0.524 | 0.720 | 0.602 | 0.616 |
| Dark + fine-tuned, λ = 10 (**ours**) | 21.45 | 0.517 | 0.721 | **0.614** | **0.625** |

Precision and recall at confidence ≥ 0.25. 0.411 → 0.625 closes about 70% of the gap between dark and normal-light
input. Image-only fine-tuning raises the number of objects found from 1,344 to 1,706 of 2,934 compared with the
off-the-shelf `w_perc.pth`, with precision unchanged at 0.712.

### Where does the gain come from?

The improvement has two separate parts, and the λ = 0 control separates them:

| Step | mAP50 | Gain | What it shows |
|---|---|---|---|
| Off-the-shelf CIDNet (`LOLv2_real/w_perc.pth`) | 0.466 | | |
| + fine-tune on LIS, image loss only (λ = 0) | 0.594 | +0.128 | adapting the enhancer to this kind of darkness and noise |
| + frozen-detector feature loss (λ = 10) | 0.625 | +0.031 | the contribution of this project's loss |

Most of the gain comes from fine-tuning on the target data at all. The detector loss then adds +0.031, which closes
about a quarter of the gap that image-only fine-tuning leaves. PSNR and SSIM barely change between λ = 0, 1 and 10, so
the extra detection accuracy is invisible to image metrics: [section 1](#1-problem) seen from the other side.

### Per-class AP50 (YOLO11s)

| Class | λ = 0 | λ = 1 | λ = 10 | Δ (λ 0 → 10) |
|---|---|---|---|---|
| Bicycle | 0.540 | 0.591 | **0.618** | +0.079 |
| Car | **0.883** | 0.881 | 0.880 | −0.003 |
| Motorbike | 0.465 | **0.509** | 0.504 | +0.039 |
| Bus | 0.784 | 0.816 | **0.833** | +0.049 |
| Bottle | 0.646 | 0.643 | **0.656** | +0.009 |
| Chair | 0.587 | 0.598 | **0.604** | +0.016 |
| Dining table | 0.275 | 0.301 | **0.301** | +0.026 |
| TV monitor | 0.572 | 0.591 | **0.605** | +0.033 |
| **mAP50** | 0.594 | 0.616 | **0.625** | +0.031 |

Compared with the image-only control, AP50 rises for 6 of 8 classes at λ = 1 and 7 of 8 at λ = 10. Bicycles gain the
most; cars, already at 0.88, are the only class where both λ > 0 are slightly lower.

### Is the difference real or noise?

Paired bootstrap over the 669 test images (2,000 resamples):

| Comparison | YOLO11s Δ mAP50 [95% CI] | YOLOv8s Δ mAP50 [95% CI] | RT-DETR-L Δ mAP50 [95% CI] |
|---|---|---|---|
| λ = 1 vs. λ = 0 | +0.022 [+0.016, +0.028] | +0.021 [+0.014, +0.027] | +0.011 [−0.001, +0.022] |
| λ = 10 vs. λ = 0 | +0.031 [+0.021, +0.043] | +0.038 [+0.028, +0.049] | +0.028 [+0.014, +0.042] |
| λ = 10 vs. λ = 1 | +0.009 [+0.002, +0.017] | +0.017 [+0.010, +0.025] | +0.017 [+0.006, +0.028] |
| λ = 0 vs. off-the-shelf CIDNet | +0.128 [+0.101, +0.151] | +0.097 [+0.074, +0.119] | +0.054 [+0.034, +0.073] |

All intervals exclude zero except λ = 1 vs. λ = 0 on RT-DETR-L. They cover test-set sampling only; each setting was
trained once and λ = 10 was picked on the test set, so the λ = 1 vs. λ = 10 comparison is exploratory (see
[Limitations](#6-limitations)).

### Is the enhancer just overfitting to YOLO11s?

A worry with a detector-based loss is that the enhancer learns tricks that only fool that one network. We evaluated the
same enhanced images with two detectors that were **never used in training**, including a transformer-based one:

| Input | YOLO11s (used in training) | YOLOv8s | RT-DETR-L |
|---|---|---|---|
| Normal-light | 0.719 | 0.679 | 0.664 |
| Dark | 0.411 | 0.361 | 0.427 |
| Off-the-shelf CIDNet | 0.466 | 0.437 | 0.491 |
| Fine-tuned, λ = 0 | 0.594 | 0.534 | 0.545 |
| Fine-tuned, λ = 1 | 0.616 | 0.555 | 0.555 |
| Fine-tuned, λ = 10 | **0.625** | **0.572** | **0.572** |

The ranking is identical for all three detectors (λ = 10 > λ = 1 > λ = 0), and λ = 10 beats λ = 0 by +0.038 on
YOLOv8s and +0.028 on RT-DETR-L (confidence intervals in the previous table). The only non-significant difference is
λ = 1 vs. λ = 0 on RT-DETR-L. The test scenes are the same for all detectors, so this shows transfer across detectors
within LIS, not across datasets.

### How does it compare with a dedicated low-light detector?

YOLA (NeurIPS 2024) is a detector designed for low light. It is a different kind of method, since it changes the
detector, so the table states what each method is allowed to use:

| Method | Detector | Input size | LIS data used | mAP50, 7 classes | mAP50, 8 classes |
|---|---|---|---|---|---|
| YOLA, official ExDark weights | YOLOv3 | 608 | none | 0.509 | – |
| YOLA, official ExDark weights | TOOD | 608 | none | 0.553 | – |
| YOLA, official ExDark weights | TOOD | 1280 | none | 0.570 | – |
| Ours, image loss only (λ = 0) | YOLO11s, frozen | 1280 | image pairs, no boxes | 0.597 | 0.594 |
| Ours (λ = 10) | YOLO11s, frozen | 1280 | image pairs, no boxes | 0.628 | 0.625 |
| YOLA fine-tuned on LIS | TOOD | 608 | dark images **with boxes** | **0.727** | **0.719** |

- Without retraining the detector or using boxes, ours is better than YOLA's official weights: at the same input size
  of 1280, +0.058 on the 7 shared classes (+0.027 already with image-only fine-tuning).
- When YOLA is fine-tuned on LIS with box labels it is better (0.719 vs. 0.625 on 8 classes). The two pipelines differ
  in detector architecture, input size and supervision, so this gap cannot be attributed to the box labels alone.
- The official YOLA weights are trained on ExDark, which has no TV-monitor class, so they are compared on the 7 shared
  classes. YOLA was fine-tuned on LIS for 24 epochs with its official config, changing only the dataset, the number
  of classes (12 → 8, classification layer re-initialised) and the batch size (4 → 2, to fit 6 GB of GPU memory).

## 6. Limitations

- **One run per setting.** The confidence intervals cover test-set sampling, not training randomness (different seeds).
- **λ was chosen by looking at test results.** Only 0, 1 and 10 were tried; a held-out validation split would be the
  stricter protocol.
- **One dataset.** LIS contains mostly static indoor and outdoor scenes. We have not shown the result on other data.
- **Needs paired data.** The feature loss needs a normal-light image of the same scene, which is easy with a tripod but
  not available for every application.
- **Extra cost at test time.** The enhancer adds about 2 M parameters and one extra network pass in front of the
  detector.
- **The YOLA comparison is not one-variable.** The fine-tuned YOLA differs from our pipeline in detector, input size
  and supervision at the same time.
- **Not every image improves.** Against image-only fine-tuning, λ = 10 finds more objects on 113 test images, the same
  number on 517 and fewer on 39.

## 7. How the project got here

1. **Reproduced HVI-CIDNet** on LOL-v2-Real. The official weights match the official numbers to within 0.001 dB PSNR
   (table below), so the starting point is trustworthy.
2. **Tried off-the-shelf enhancement + detection on night-driving data** (DarkDriving, BDD100K samples). Enhancement made
   detection worse there too, but those datasets were a poor fit: cars are tiny, oncoming headlights wash out whole
   vehicles, and BDD100K's day and night images are not paired, so the feature loss could not be used.
3. **Moved to LIS**, which has pixel-aligned dark/normal pairs and box labels for evaluation, and confirmed the problem on
   the full test set ([section 1](#1-problem)).
4. **Trained with the frozen-detector loss**, then checked significance, other detectors, and a dedicated low-light
   detector ([section 5](#5-detailed-results)).

Details and the abandoned directions are in the [experiment log](docs/experiment_log_zh.md) (Chinese).

### Reproduction of HVI-CIDNet (LOL-v2-Real test set, 100 images)

| Weights | GT-mean correction | Official PSNR / SSIM / LPIPS | Ours |
|---|---|---|---|
| `LOLv2_real/w_perc.pth` | yes | 28.1387 / 0.8920 / 0.1008 | 28.1397 / 0.8920 / 0.1007 |
| `LOLv2_real/best_PSNR.pth` | no | 23.9040 / 0.8656 / 0.1219 | 23.9044 / 0.8656 / 0.1219 |
| `LOLv2_real/best_SSIM.pth` | no | 23.8975 / 0.8705 / 0.1185 | 23.8975 / 0.8705 / 0.1185 |

"GT-mean correction" rescales the output to the ground truth's mean brightness before scoring (`measure.py
--use_GT_mean`), as in the official evaluation. For `w_perc.pth`, the checkpoint all our fine-tuning starts from, the
same outputs score 23.23 dB / 0.864 without the correction and 28.14 dB / 0.892 with it. All LIS numbers in this README
are computed **without** the correction.

## Installation

Requirements: an NVIDIA GPU (training needs about 5 GB of memory), conda, and a driver that supports CUDA 11.8.
Developed and tested on Windows 10 with Python 3.8, PyTorch 2.0.1 and CUDA 11.8; exact package versions are in
[`logs/env_versions.txt`](logs/env_versions.txt).

```bash
git clone --recurse-submodules https://github.com/BobRuan/llie-frozen-detector.git
cd llie-frozen-detector
```

If you cloned without `--recurse-submodules`, run `git submodule update --init`.

**Main environment `cidnet`** (everything except the YOLA baseline):

```bash
conda create -y -n cidnet python=3.8
conda activate cidnet
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r envs/requirements-cidnet.txt
```

**Baseline environment `yola`** (only for the YOLA comparison; adds MMDetection 3.3):

```bash
conda create -y -n yola --clone cidnet
conda activate yola
pip install mmengine==0.10.4
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html
pip install -r envs/requirements-yola.txt
```

On Linux, `bash envs/setup_envs.sh` runs both blocks above.

## Data and weights

Datasets and weights are not stored in this repository. One script downloads everything into `data/` and `weights/`
(files that already exist are skipped):

```bash
conda activate cidnet
python scripts/download_all.py           # official CIDNet weights, our weights, detectors, LIS (~4.4 GB), LOL-v2 (~1 GB)
python scripts/download_all.py --yola    # additionally, YOLA weights (official and fine-tuned on LIS)
```

| What | Source |
|---|---|
| Our fine-tuned HVI-CIDNet (λ = 0 / 1 / 10) | [BobRuan174/llie-frozen-detector](https://huggingface.co/BobRuan174/llie-frozen-detector) |
| Official HVI-CIDNet weights | [Fediory/HVI-CIDNet](https://huggingface.co/Fediory/HVI-CIDNet), checked against recorded SHA256 |
| YOLO11s, YOLOv8s, RT-DETR-L | Ultralytics releases (COCO-pretrained) |
| YOLA official weights | [MingboHong/YOLA](https://github.com/MingboHong/YOLA) Google Drive links |
| YOLA fine-tuned on LIS | [BobRuan174/llie-yola-lis](https://huggingface.co/BobRuan174/llie-yola-lis), or reproduce with `scripts/train_yola_lis.py` |
| LIS | [Linwei-Chen/LIS](https://github.com/Linwei-Chen/LIS) (official Google Drive) |
| LOL-v2 | Google Drive mirror provided by [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer) |

## Usage

All commands run from the repository root in the `cidnet` environment unless noted.

**1. Enhance your own images** with the trained model:

```bash
python scripts/infer_folder.py --input <folder of dark images> --output <output folder> \
    --weight weights/lis_ft/yolo_feat_w10/epoch_050.pth
```

**2. Reproduce all results without training** (uses the downloaded weights; about half an hour on a 6 GB laptop GPU,
mostly enhancement at about 0.4 s per image per model):

```bash
# Table "Does it help?": all baselines + our three models, frozen YOLO11s
python scripts/run_pipeline_lis.py --data data/LIS/test --out outputs/lis_test \
    --weights ft_image_only=weights/lis_ft/image_only/epoch_050.pth \
              ft_yolo_feat=weights/lis_ft/yolo_feat/epoch_050.pth \
              ft_yolo_feat_w10=weights/lis_ft/yolo_feat_w10/epoch_050.pth
# Bootstrap confidence intervals + YOLOv8s and RT-DETR-L (reuses the enhanced images from the previous step)
python scripts/eval_lis_robustness.py
# Figures in "Results at a glance"
python scripts/make_readme_figures.py --triplet_ids 139 359 1519 3461 3369 \
    --ids 379 3787 183 1639 3831 3209
```

Each run writes a `.log` and a `.json` with all numbers to `logs/`.

**3. Train the enhancer** (2.8 to 3.2 hours per run on a 6 GB RTX 3060 Laptop GPU):

```bash
python scripts/train_lis.py --name image_only    --yolo_weight 0    # control, λ = 0
python scripts/train_lis.py --name yolo_feat     --yolo_weight 1    # λ = 1
python scripts/train_lis.py --name yolo_feat_w10 --yolo_weight 10   # λ = 10 (ours)
```

Weights are saved to `weights/lis_ft/<name>/`. Add `--resume` to continue an interrupted run; `--batch` can be raised
on a larger GPU. Then rerun step 2.

**4. Reproduce HVI-CIDNet on LOL-v2-Real** (about 2 minutes):

```bash
python scripts/reproduce_lolv2_real.py
```

**5. YOLA baseline** (in the `yola` environment):

```bash
conda activate yola
python scripts/run_yola_lis.py --checkpoint weights/yola/tood_exdark/753.pth                 # official weights, input 608
python scripts/run_yola_lis.py --checkpoint weights/yola/tood_exdark/753.pth --scale 1280    # official weights, input 1280
python scripts/run_yola_lis.py --checkpoint weights/yola/yolov3_exdark/727.pth \
    --config code/YOLA/configs/yolov3/yolov3_yola_exdark.py                                  # YOLOv3 variant
python scripts/train_yola_lis.py --batch 2                                                   # fine-tune on LIS (~1.3 h)
python scripts/run_yola_lis.py --config scripts/yola_configs/tood_yola_lis.py \
    --checkpoint weights/yola_lis_ft/tood_lis/epoch_24.pth                                   # fine-tuned weights
```

## Where each number comes from

Every number in this README is in a result file under [`logs/`](logs):

| README content | Result file |
|---|---|
| Sections 1 and 5 (YOLO11s tables, incl. precision and per-class AP50): baselines, λ = 0 and 1 | `pipeline_lis_20261014_132848.json` |
| Sections 1 and 5: λ = 10 | `pipeline_lis_20261016_034536.json` |
| Our 7-class mAP50 in the YOLA table | mean of the `per_class_AP50` entries above, without `tvmonitor` |
| Confidence intervals, YOLOv8s and RT-DETR-L | `robustness_lis_20261025_133621.json` |
| YOLA, official TOOD weights, input 608 / 1280 | `yola_lis_dark_20261015_064729.json` / `yola_lis_dark_20261015_064832.json` |
| YOLA, official YOLOv3 weights | `yola_lis_dark_20261015_065011.json` |
| YOLA fine-tuned on LIS (8 classes; 7-class value = mean of its per-class AP50 without `tvmonitor`) | `yola_lis_dark_20261016_065756.json` |
| Training curves | `train_lis_image_only_*.log`, `train_lis_yolo_feat_*.log`, `train_lis_yolo_feat_w10_*.log`, `train_yola_lis_tood.log` |
| HVI-CIDNet reproduction on LOL-v2-Real | `repro_lolv2_real_results.json` |
| Software versions | `env_versions.txt` |

The remaining logs are from the exploration phase (DarkDriving, BDD100K, LIS samples) described in
[section 7](#7-how-the-project-got-here).

## Repository structure

```
code/HVI-CIDNet/      official HVI-CIDNet (git submodule, unmodified)
code/YOLA/            official YOLA (git submodule, unmodified)
scripts/              all project code (see below)
scripts/yola_configs/ YOLA config for LIS (inherits the official ExDark config)
envs/                 environment files and setup script
logs/                 raw logs and result JSON files behind every number in this README
docs/                 figures (incl. the method figure framework.png and its draw.io source) and the experiment log
figure2_originals/    source images and λ = 10 detections (detections_lambda10.json) for Fig. 2 of the report
ENGR_501_Project_Report_in_IEEE-2.pdf                                 final project report (IEEE format, 8 pages)
Detection-Driven Low-Light Enhancement with a Frozen Detector.pptx    presentation slides
data/ weights/ outputs/   created by the scripts, not tracked
```

| Script | Purpose |
|---|---|
| `train_lis.py` | fine-tune HVI-CIDNet with the image loss + frozen-detector feature loss |
| `run_pipeline_lis.py` | enhance the LIS test set with every method, compute PSNR/SSIM and YOLO11s mAP50 |
| `eval_lis_robustness.py` | bootstrap confidence intervals and evaluation with YOLOv8s / RT-DETR-L |
| `infer_folder.py` | enhance a folder of images (tiled for large images) |
| `reproduce_lolv2_real.py`, `check_infer_matches_official.py` | reproduce the official HVI-CIDNet results; check our inference code matches theirs |
| `run_yola_lis.py`, `train_yola_lis.py` | YOLA baseline: evaluate and fine-tune on LIS |
| `download_all.py`, `fetch_lis_full.py`, `make_lis_coco.py`, `check_lis_classes.py` | download data and weights; convert and check LIS annotations |
| `make_readme_figures.py`, `make_lis_gallery.py`, `make_comparison.py` | figures |
| `upload_to_hf.py` | publish trained weights to Hugging Face |
| `run_pipeline_darkdriving.py`, `run_pipeline_bdd100k.py`, `fetch_*_sample.py`, `fetch_lis_sample.py` | exploration phase on driving data and LIS samples; `run_pipeline_darkdriving.py` also holds the shared mAP50 evaluation code |

## References

1. Q. Yan et al. *HVI: A New Color Space for Low-light Image Enhancement.* CVPR 2025.
   [Code](https://github.com/Fediory/HVI-CIDNet) (MIT License).
2. L. Chen et al. *Instance Segmentation in the Dark.* International Journal of Computer Vision, 2023.
   [Dataset](https://github.com/Linwei-Chen/LIS).
3. M. Hong et al. *You Only Look Around: Learning Illumination-Invariant Feature for Low-light Object Detection.*
   NeurIPS 2024. [Code](https://github.com/MingboHong/YOLA).
4. G. Jocher and J. Qiu. *Ultralytics YOLO11*, 2024; G. Jocher et al. *Ultralytics YOLOv8*, 2023.
   [Code](https://github.com/ultralytics/ultralytics).
5. Y. Zhao et al. *DETRs Beat YOLOs on Real-time Object Detection* (RT-DETR). CVPR 2024.
6. C. Feng et al. *TOOD: Task-aligned One-stage Object Detection.* ICCV 2021.
7. W. Yang et al. *Sparse Gradient Regularized Deep Retinex Network for Robust Low-Light Image Enhancement* (LOL-v2).
   IEEE Transactions on Image Processing, 2021.
8. Y. P. Loh and C. S. Chan. *Getting to Know Low-light Images with the Exclusively Dark Dataset* (ExDark). Computer
   Vision and Image Understanding, 2019.
9. T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014.
10. K. Chen et al. *MMDetection: Open MMLab Detection Toolbox and Benchmark.* arXiv:1906.07155, 2019.
11. W. Liu et al. *Image-Adaptive YOLO for Object Detection in Adverse Weather Conditions* (IA-YOLO). AAAI 2022.
12. M. Li, H. Zhao and X. Guo. *LIME-Eval: Rethinking Low-light Image Enhancement Evaluation via Object Detection.*
    arXiv:2410.08810, 2024.
13. Y. Gu et al. *Improving Visual and Downstream Performance of Low-Light Enhancer with Vision Foundation Models
    Collaboration* (FoCo). CVPR 2025.
14. J. Cheng, B. Xu and W. Pan. *Generative Low-Light Enhancement for Computer Vision: Revisiting the Gap between
    Perceptual Quality and Detection Utility* (DBDiff). CVPR Workshops 2026.
15. Z. Wang et al. *Image Quality Assessment: From Error Visibility to Structural Similarity* (SSIM). IEEE Transactions
    on Image Processing, 2004.
16. B. Efron. *Bootstrap Methods: Another Look at the Jackknife.* Annals of Statistics, 1979.

## License

The code in this repository is released under the [MIT License](LICENSE). Submodules, datasets and third-party weights
keep their own licenses.
