---
language:
  - en
  - id
license: apache-2.0
library_name: timm
pipeline_tag: image-classification
tags:
  - mobilenetv4
  - computer-vision
  - cultural-heritage
  - indonesian-batik
  - edge-cnn
  - research-artifact
---

<h1 align="center">🧵 Indonesian Batik Classifier — MobileNetV4 Adaptation</h1>

<p align="center">
  A reproducible single-source baseline and modernized inference/audit artifact for 38-class Indonesian batik motif classification, using <code>timm/mobilenetv4_conv_medium</code> for efficient edge deployment. Weights hosted on Hugging Face Hub.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white">
  <img alt="timm" src="https://img.shields.io/badge/timm-0077B5">
  <img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue">
  <img alt="Hugging Face" src="https://img.shields.io/badge/🤗%20Hugging%20Face-Model-ffcf4b">
</p>

---

## 📊 Dataset & Split

Built on `muhammadsalmanalfaridzi/Batik-Indonesia` (38 classes):

- **2,599** entries scanned · **2** unreadable files logged in `skipped_images.json` · **2,496** images retained after SHA-256 deduplication
- Stratified **80/10/10** split → `train = 1,987`, `val = 235`, `test = 274`

## 🏗 Model & Differences vs. Raw Checkpoint

- **Architecture:** `mobilenetv4_conv_medium.e500_r256_in1k` (256×256 input, ImageNet normalization) with `strict=True` checkpoint loading.
- **Label alignment:** `config.json` (`id2label`/`label2id`) and `label_map.json` aligned to the checkpoint's lexicographical `ckpt["labels"]` order so inference resolves to motif names, not raw indices.
- **Weights:** canonical `model.pt` (34.4 MB) lives on Hugging Face Hub, not in Git (local staging `_hf_model_stage` removed for disk hygiene).

## 📈 Evaluation

| Metric | Value |
|--------|------:|
| Test accuracy | **70.07%** |
| Test macro-F1 | **0.5846** |
| Best val macro-F1 | **0.6521** |

> ⚠️ Peak scores near `1.0` reflect earlier recall-heavy / precision-looser behavior. Treat raw softmax probabilities as **uncalibrated** until temperature scaling or OOD threshold checks are applied.

## ⚖️ Scope & Licensing

Portfolio / research benchmark only; no commercial warranty or redistribution of third-party raw datasets. Dataset licenses and terms were not independently cleared for commercial packaging.

## 🤝 Commercial Inquiries

For custom edge distillation, evaluation pipelines, cross-dataset benchmarks, or enterprise deployments, see **SleepyNeuron** (`artha.agastya@gmail.com`).

---

<p align="center">
  Built with 🇮🇩 by <a href="https://github.com/arthaAgastya">I Made Artha Agastya, Ph.D.</a> · Apache-2.0
</p>
