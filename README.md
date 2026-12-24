---
language:
  - en
  - id
license: apache-2.0
library_name: timm
pipeline_tag: image-classification
base_model: timm/mobilenetv4_conv_medium.e500_r256_in1k
tags:
  - mobilenetv4
  - computer-vision
  - cultural-heritage
  - indonesian-batik
  - edge-cnn
  - research-artifact
datasets:
  - muhammadsalmanalfaridzi/Batik-Indonesia
model:
  - https://huggingface.co/artha-agastya/indonesian-batik-classifier-mobilenetv4
metrics:
  - accuracy
  - f1
Scope: Portfolio / research benchmark only; no commercial warranty or redistribution of third-party raw datasets.
Source check: Dataset licenses and terms were not independently cleared for commercial packaging.
---

# Indonesian Batik Classifier — MobileNetV4 Adaptation

**Author:** I Made Artha Agastya, Ph.D.  
**Status:** Reproducible single-source baseline and modernized inference/audit artifact (weights hosted on Hugging Face Hub; local HPC staging directory `_hf_model_stage` removed for disk hygiene).

## Relationship to Source Dataset & Prior Audits
This repository builds on the 38-class Indonesian batik motif classification task using `muhammadsalmanalfaridzi/Batik-Indonesia` (2,599 entries scanned; 2 unreadable files logged in `skipped_images.json`; 2,496 images retained after SHA-256 deduplication; stratified `80/10/10` split: `train = 1,987`, `val = 235`, `test = 274`). Canonical weights (`model.pt`, 34.4 MB) live on Hugging Face Hub at `artha-agastya/indonesian-batik-classifier-mobilenetv4` rather than inside Git.

## Differences vs. Raw Checkpoint Baseline
- **Architecture & Resolution:** `mobilenetv4_conv_medium.e500_r256_in1k` (`256x256` input, ImageNet normalization) with `strict=True` checkpoint loading.
- **Label Alignment & Metadata:** `config.json` (`id2label` / `label2id`) and `label_map.json` are aligned to the checkpoint's lexicographical `ckpt["labels"]` order so inference outputs resolve to motif names instead of raw indices.
- **Evaluation & Calibration:** Baseline test accuracy `70.07%`, test macro-F1 `0.5846`, and best validation macro-F1 `0.6521`. Peak scores near `1.0` reflect earlier recall-heavy/precision-looser behavior; treat raw softmax probabilities as uncalibrated until temperature scaling or OOD threshold checks are applied.

## Commercial Inquiries
For custom edge distillation, evaluation pipelines, cross-dataset benchmarks, or enterprise deployments, see **SleepyNeuron** (`artha.agastya@gmail.com`).
