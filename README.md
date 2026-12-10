# TimesFM Geomagnetic Forecasting

Evaluating zero-shot forecasting, historical context-length sensitivity, and Low-Rank Adaptation (LoRA) of TimesFM 2.5 on geomagnetic time-series data, with an emphasis on forecasting accuracy and temporal structure preservation.

## Overview

This project investigates the transferability of pretrained time-series foundation models to geomagnetic forecasting. Specifically, it evaluates **Google Research's TimesFM 2.5** on three geomagnetic indices: Dst, AE, and Kp.

The primary objectives are to determine how effectively TimesFM generalizes to specialized geophysical time series without task-specific training, how historical context length influences forecasting performance, and whether parameter-efficient fine-tuning improves forecasting accuracy and temporal structure preservation.

This project is being developed as part of **DS 733: Deep Unsupervised Learning** at the New Jersey Institute of Technology (NJIT).

## Research Objectives

The project investigates four research directions:

1. **Zero-Shot Forecasting:** Evaluate pretrained TimesFM 2.5 directly on geomagnetic time series without updating model parameters, comparing its predictions against a persistence baseline.
2. **Historical Context-Length Sensitivity:** Investigate how increasing the amount of historical information available to TimesFM affects forecasting performance without modifying pretrained parameters.
3. **LoRA Fine-Tuning:** Adapt TimesFM 2.5 to geomagnetic data using low-rank parameter updates and investigate whether domain-specific adaptation improves forecasting accuracy.
4. **Temporal Structure Preservation:** Investigate whether incorporating first-order temporal differences into the training objective improves the model's ability to reproduce the temporal structure of geomagnetic observations.

## Datasets

The project focuses on geomagnetic indices describing different aspects of Earth's magnetic environment.

| Index | Description | Original Resolution | Evaluation Resolution |
|---|---|---|---|
| **Dst** | Disturbance Storm Time index, measuring large-scale geomagnetic disturbances | 1 hour | 1 hour |
| **AE** | Auroral Electrojet index, describing auroral-zone geomagnetic activity | 1 minute | 15 minutes |
| **Kp** | Planetary geomagnetic index, characterizing global geomagnetic activity | 3 hours | 3 hours |

The AE dataset is aggregated into 15-minute intervals using the mean of the original minute-resolution observations to reduce computational cost while retaining finer temporal information than hourly aggregation.

### Data Sources

- **World Data Center for Geomagnetism, Kyoto:** Historical Dst and AE indices.
- **Geomagnetic index archives:** Historical Kp measurements.

The experiments use historical geomagnetic observations spanning approximately 2000–2020.

## Methodology

### Data Preparation

- Acquire historical geomagnetic index measurements.
- Inspect temporal coverage, missing values, and data quality.
- Convert timestamps and preprocess index measurements.
- Aggregate AE observations into 15-minute intervals.
- Generate sliding historical context windows and forecasting targets.
- Chronologically partition the data into training, validation, and held-out testing subsets for domain-specific adaptation.

### Zero-Shot Forecasting

Pretrained TimesFM 2.5 is evaluated without updating its parameters.

Each index is evaluated using seven days of historical context and a 24-hour forecasting horizon, with one forecast origin per day.

| Index | Context Observations | Forecast Observations |
|---|---:|---:|
| Dst | 168 | 24 |
| Kp | 56 | 8 |
| AE | 672 | 96 |

A persistence baseline predicts that the most recently observed value remains constant throughout the forecasting horizon.

Both methods are evaluated against identical targets using Mean Absolute Error (MAE).

### Historical Context-Length Sensitivity

To investigate how TimesFM uses historical observations, context durations of **24, 72, 168, 336, and 720 hours** are evaluated.

Forecast origins and targets are held fixed within each index, ensuring that differences in forecasting accuracy reflect changes in historical context rather than changes in the evaluation windows.

No model parameters are updated during these experiments.

### LoRA Adaptation

Parameter-efficient fine-tuning is performed independently for each geomagnetic index. The pretrained TimesFM parameters remain frozen while low-rank adapters are introduced into the query, key, value, and output projections of all 20 Transformer decoder layers.

The resulting configuration contains **1,638,400 trainable parameters out of 232,927,680 total parameters**, corresponding to approximately **0.7034%** of the model.

#### Data Partitioning

Each geomagnetic time series is chronologically divided into:

- Training: 80%
- Validation: 10%
- Testing: 10%

Forecasting windows are generated independently within each subset to prevent windows from crossing partition boundaries.

All adaptation experiments use seven days of historical context, a 24-hour forecasting horizon, and a 24-hour stride.

#### Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Weight decay | 0.01 |
| Batch size | 128 |
| Maximum epochs | 20 |
| Early stopping patience | 3 epochs |
| Minimum relative improvement | 0.1% |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Trainable parameters | 0.7034% |

The best adapter checkpoint is selected according to validation performance and restored before held-out evaluation.

#### Training Objectives

Two types of training objectives are investigated:

**Mean Absolute Error (MAE)**

The conventional MAE objective minimizes pointwise differences between predicted and observed geomagnetic values.

**MAE with First-Order Difference Loss**

An additional loss term penalizes discrepancies between successive temporal changes in the predicted and observed sequences.

The combined objective is defined as:

`L_combined = MAE(predictions, targets) + λ × MAE(Δpredictions, Δtargets)`

where Δ represents the first-order temporal difference operator.

Experiments investigate difference-loss coefficients of λ = 1 and λ = 2 to determine whether increasing the emphasis on temporal changes improves forecasting behavior.

All trained models are evaluated using MAE on the held-out test set, regardless of their training objective.

## Experimental Results

### Zero-Shot Forecasting

TimesFM 2.5 outperformed persistence across all three geomagnetic indices.

| Index | Persistence MAE | Zero-Shot MAE | Relative Improvement |
|---|---:|---:|---:|
| Dst | 9.1675 | 8.1861 | 10.71% |
| Kp | 0.9611 | 0.8693 | 9.55% |
| AE | 129.7460 | 112.5880 | 13.22% |

![Zero-Shot Forecast Comparison](results/figures/zero_shot_vs_persistence_forecast.png)

The results suggest that TimesFM's pretrained representations transfer reasonably well to geomagnetic forecasting without domain-specific fine-tuning.

Individual forecast visualizations show relatively smooth predicted trajectories, particularly for AE, suggesting that the model may struggle to reproduce rapid geomagnetic fluctuations despite achieving lower aggregate MAE than persistence.

### Context-Length Sensitivity

![Context-Length Sensitivity](results/figures/context_length_sensitivity.png)

Relative MAE improvement over persistence:

![Improvement Over Persistence](results/figures/context_length_improvement.png)

Across all three indices, TimesFM's forecasting accuracy improves as additional historical context becomes available.

The 720-hour context achieved the lowest MAE across all three geomagnetic indices among the evaluated context lengths.

These results demonstrate context-length sensitivity without parameter updates. They do not, by themselves, establish few-shot or example-based in-context learning.

### LoRA Adaptation

Domain-specific LoRA adaptation was successfully implemented and evaluated on held-out geomagnetic observations.

The MAE-trained model outperformed persistence across all three indices.

| Index | Persistence MAE | LoRA MAE | Relative Improvement |
|---|---:|---:|---:|
| Dst | 6.5493 | 5.5239 | 15.66% |
| Kp | 0.8548 | 0.6938 | 18.83% |
| AE | 93.5534 | 77.0983 | 17.59% |

![LoRA Forecast Comparison](results/figures/lora_vs_persistence_forecast.png)

Preliminary results indicate that domain-specific adaptation provides promising improvements in forecasting accuracy. However, a direct comparison against zero-shot TimesFM requires evaluation on identical held-out forecasting windows.

### First-Order Difference Loss

The combined training objective was evaluated using two different difference-loss coefficients.

The following table reports the percentage reduction in held-out MAE relative to persistence.

| Index | LoRA (MAE) | Combined (λ = 1) | Combined (λ = 2) |
|---|---:|---:|---:|
| Dst | 15.66% | 15.64% | 15.66% |
| Kp | 18.83% | 19.27% | 19.13% |
| AE | 17.59% | 17.55% | 17.56% |

![Combined Loss Forecast Comparison](results/figures/lora_combined_loss_vs_persistence_forecast.png)

The introduction of first-order difference loss produced minimal changes in aggregate MAE relative to conventional MAE-based adaptation.

Preliminary forecast visualizations also indicate that both training objectives continue to exhibit relatively smooth predictions, particularly during periods of rapid geomagnetic activity.

These observations suggest that explicitly supervising first-order temporal differences may provide limited additional benefits under the investigated configurations. A dedicated temporal structure evaluation is necessary before drawing definitive conclusions.

### Evaluation Metrics

The experiments currently use:

- **Mean Absolute Error (MAE):** Average absolute difference between forecasts and observed values.
- **Relative MAE Improvement:** Percentage reduction in MAE compared with persistence.

The final comparative evaluation will additionally investigate:

- **Temporal Geometric Similarity Index (TGSI):** An evaluation metric intended to quantify geometric similarity between predicted and observed temporal sequences.

TGSI will complement MAE by evaluating temporal structure rather than relying exclusively on pointwise forecasting accuracy.

## Repository Structure

| Notebook | Purpose |
|---|---|
| `01_data_preparation_preprocessing.ipynb` | Data acquisition, inspection, and preprocessing |
| `02_zero_shot_evaluation.ipynb` | Persistence baseline, zero-shot forecasting, and context-length sensitivity |
| `03_lora_training.ipynb` | Domain-specific adaptation, alternative training objectives, and preliminary evaluation |
| `04_comparative_evaluation.ipynb` | Comprehensive matched evaluation and temporal structure analysis (planned) |

## Project Status

**Status: Zero-Shot, Context-Length, and LoRA Experiments Completed; Comprehensive Evaluation Pending**

- [x] Research proposal approved
- [x] Acquire Dst, Kp, and AE datasets
- [x] Preprocess geomagnetic time-series data
- [x] Establish persistence forecasting baseline
- [x] Implement TimesFM 2.5 zero-shot evaluation
- [x] Evaluate Dst, Kp, and AE forecasting
- [x] Implement historical context-length sweep
- [x] Compare zero-shot forecasts against persistence
- [x] Implement chronological training, validation, and testing partitions
- [x] Implement LoRA adaptation
- [x] Implement validation-based early stopping and checkpoint selection
- [x] Evaluate MAE-based LoRA training
- [x] Evaluate combined MAE and first-order difference loss
- [x] Conduct difference-loss coefficient sensitivity experiments
- [x] Save trained LoRA adapters and experimental outputs
- [x] Compare LoRA forecasts against persistence
- [ ] Implement TGSI evaluation
- [ ] Compare all forecasting methods on identical held-out windows
- [ ] Analyze temporal structure preservation
- [ ] Complete final research paper

## Reproducibility

The repository includes saved zero-shot and LoRA forecasting outputs in compressed NumPy (`.npz`) format, containing model predictions and corresponding targets.

LoRA experimental outputs additionally include training histories, validation histories, best validation performance, selected epochs, and held-out evaluation metrics.

Trained LoRA adapters are stored separately from the pretrained model using PEFT and the Safetensors format.

Context-length experiment results are stored in JSON format.

These outputs allow evaluation metrics and visualizations to be reproduced without repeating model training or inference, provided the corresponding evaluation windows are aligned.

The experiments use the pretrained TimesFM 2.5 model, PyTorch, Hugging Face Transformers, and PEFT.

Training was performed on an NVIDIA GeForce RTX 5070 Ti with 16 GB of VRAM.

## References

- [TimesFM — Google Research](https://github.com/google-research/timesfm)
- [TimesFM 2.5 — Hugging Face](https://huggingface.co/google/timesfm-2.5-200m-transformers)
- [World Data Center for Geomagnetism, Kyoto](https://wdc.kugi.kyoto-u.ac.jp/)
- [Kyoto Dst Index Portal](https://wdc.kugi.kyoto-u.ac.jp/dstdir/index.html)