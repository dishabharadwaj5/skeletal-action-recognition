# PoseBridge: Diffusion-Based Keypoint Mapping Between OpenPose and MediaPipe

**Diffusion-Based Skeleton Mapping and Complex Human Action Recognition**

[![Python](https://img.shields.io/badge/Python-3.x-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## Overview

PoseBridge is a deep learning framework that bridges two different human pose estimation representations: **MediaPipe Pose (33 landmarks)** and **OpenPose BODY_25 (25 keypoints)**.

The project introduces a diffusion-based keypoint refinement mechanism to improve skeletal alignment between different pose estimation frameworks. It further extends skeleton-based recognition to complex human activities composed of multiple atomic actions using Spatio-Temporal Graph Convolutional Networks (ST-GCN) and graph attention.

The framework combines anatomical keypoint mapping, conditional diffusion models, temporal skeleton encoding, and graph-based reasoning to recognize complex human activities.

## Key Features

- **Cross-Framework Keypoint Mapping:** Converts MediaPipe's 33 landmarks into OpenPose BODY_25 representation.
- **Diffusion-Based Refinement:** Uses DDPM and DDIM to improve anatomical alignment over deterministic rule-based mapping.
- **Skeleton-Based Action Recognition:** Extracts spatial and temporal features using ST-GCN.
- **Complex Activity Recognition:** Uses graph attention to model temporal relationships between atomic actions.
- **Medical vs. Everyday Classification:** Performs an additional binary classification of activity sequences.
- **AI-Based Explanations:** Integrates Gemini 3.5 Flash-Lite to generate natural-language explanations of predictions.

## System Architecture

The framework consists of five major stages:

1. **Input:** Accepts video files or pre-extracted MediaPipe landmarks.
2. **Mapping:** Normalizes landmarks, applies anatomical mapping, and performs conditional DDPM/DDIM residual refinement to generate BODY_25 skeletons.
3. **Recognition:** Divides skeleton sequences into overlapping temporal windows, extracts features using ST-GCN, and applies graph attention for complex-action recognition.
4. **Explanation:** Generates timestamped explanations using detected actions and model confidence.
5. **Presentation:** Supports command-line inference and a Gradio-based web interface.

## Methodology

### 1. Anatomical Keypoint Mapping

MediaPipe Pose landmarks are converted into OpenPose BODY_25 using deterministic anatomical correspondences. Missing or non-directly corresponding joints are estimated using nearby landmarks.

### 2. Conditional Residual Diffusion

A conditional diffusion model learns the residual difference between the initial rule-based mapping and the corresponding OpenPose skeleton.

Two sampling approaches are evaluated:

- **DDPM:** 200 stochastic reverse steps with eight candidate residual skeletons, selecting the medoid.
- **DDIM:** 25 deterministic sampling steps with zero-start initialization.

A label-free selection mechanism evaluates anatomical and temporal consistency. DDIM was selected for approximately 98% of evaluated frames.

### 3. Complex Action Recognition

- Skeleton sequences are normalized and resampled to 15 FPS.
- Sequences are divided into 32-frame windows with a stride of 16.
- ST-GCN extracts 128-dimensional embeddings and 60 atomic-action probabilities.
- An action graph connects adjacent and semantically similar windows.
- Graph attention and attention pooling generate the final complex-action and medical/everyday predictions.

### 4. Natural Language Explanation

Gemini 3.5 Flash-Lite generates explanations using predicted activities, confidence scores, and detected action timelines. The language model does not modify the classification results.

## Dataset

Experiments use skeleton data extracted from the **NTU RGB+D dataset**.

| Dataset Component | Details |
|---|---:|
| Keypoint mapping clips | 60 |
| Paired mapping frames | 5,298 |
| Complex activity classes | 20 |
| Total complex sequences | 904 |
| Medical sequences | 100 |
| Everyday sequences | 804 |
| Training sequences | 640 |
| Validation sequences | 132 |
| Testing sequences | 132 |

Complex activities are constructed by combining atomic action clips in temporal order.

## Experimental Results

### Keypoint Mapping Performance

Evaluation on 5,298 paired frames:

| Method | MPJPE ↓ | PCK@0.1 ↑ | PCK@0.2 ↑ |
|---|---:|---:|---:|
| Rule-Based Mapping | 0.0632 | 87.53% | 97.83% |
| DDIM Refinement | **0.0532** | **92.50%** | 97.72% |

DDIM refinement achieves approximately **15.85% reduction in MPJPE** and improves PCK@0.1 by 4.97 percentage points.

### Complex Action Recognition

| Experiment | Real | Generated | Heuristic |
|---|---:|---:|---:|
| Generated-to-Generated | – | 99.5% | – |
| Real-to-All | 100.0% | 94.9% | 84.3% |
| Heuristic-to-Heuristic | – | – | 100.0% |

A model trained on real skeletons transfers better to diffusion-generated skeletons than to heuristic skeletons.

### Medical vs. Everyday Classification

| Input Setting | Accuracy | Balanced Accuracy |
|---|---:|---:|
| Generated-to-Generated | 100.0% | 100.0% |
| Real-to-All (Real) | 100.0% | 100.0% |
| Real-to-All (Generated) | 98.5% | 99.1% |
| Real-to-All (Heuristic) | 88.4% | 93.4% |

*Note: Results apply to the evaluated dataset and do not represent clinical validation.*

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Pose Estimation | MediaPipe Pose, OpenPose |
| Generative Models | DDPM, DDIM |
| Action Recognition | ST-GCN |
| Graph Learning | Graph Attention Networks |
| Numerical Processing | NumPy |
| Natural Language Explanation | Google Gemini API |
| Interface | Gradio |

## Repository Setup

Clone the repository:

```bash
git clone https://github.com/dishabharadwaj5/skeletal-action-recognition.git

cd skeletal-action-recognition
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure your Gemini API key if explanation generation is enabled:

```bash
GEMINI_API_KEY=your_api_key
```

Run video inference:

```bash
python predict_video.py
```

Launch the web interface:

```bash
python app.py
```

*Note: These commands reflect the intended entry points shown in the project architecture. Ensure the corresponding files, dependencies, model checkpoints, and configuration are present in the repository.*

## Limitations and Future Work

- Limited number of source clips used for evaluation.
- Synthetic construction of complex activity sequences.
- Limited validation across unseen subjects, viewpoints, and environments.
- Scope for improving window-level atomic action recognition.

Future work includes expanding the dataset, improving cross-dataset generalization, enhancing window-level recognition, and supporting real-time video streams.

## Research Publication

**Title:** PoseBridge: Diffusion-Based Keypoint Mapping Between OpenPose and MediaPipe

**Authors:** Dhvani Amit Banker, Disha Bharadwaj, Vajra Dindakurthi, Godha Kanchi Mandya, and Gayathri T.

**Institution:** Department of Computer Science and Engineering, PES University, Bengaluru, India.

## Acknowledgements

This work builds upon MediaPipe Pose, OpenPose, NTU RGB+D, denoising diffusion models, and graph-based skeleton action recognition research.

---

**PoseBridge — Bridging skeletal representations through diffusion-based learning and enabling complex human activity recognition.**

**Repository:** https://github.com/dishabharadwaj5/skeletal-action-recognition
