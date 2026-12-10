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

In the original full-period evaluation, TimesFM 2.5 outperformed persistence across all three geomagnetic indices. These results are separate from the matched held-out comparison below.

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

### Matched Held-Out Evaluation

The original zero-shot evaluation covered the full available evaluation period, whereas LoRA was evaluated on the chronological held-out test subset. To enable a fair comparison, zero-shot inference and persistence were reevaluated on the exact test windows used for LoRA.

The reconstructed targets were verified against the saved LoRA targets for all three indices. The matched evaluation contains 750 Dst, 751 Kp, and 750 AE forecast windows, each with a seven-day context and a 24-hour horizon.

#### Mean Absolute Error

| Index | Persistence | Zero-Shot | LoRA (MAE) | LoRA (Combined) |
|---|---:|---:|---:|---:|
| Dst | 6.5493 | 5.7692 | 5.5453 | **5.5118** |
| Kp | 0.8548 | 0.7295 | 0.6955 | **0.6945** |
| AE | 93.5534 | 81.3849 | 77.0610 | **77.0339** |

#### Relative MAE Improvement over Persistence

| Index | Zero-Shot | LoRA (MAE) | LoRA (Combined) |
|---|---:|---:|---:|
| Dst | 11.91% | 15.33% | **15.84%** |
| Kp | 14.65% | 18.63% | **18.75%** |
| AE | 13.01% | 17.63% | **17.66%** |

Conventional MAE-based LoRA reduces MAE relative to zero-shot TimesFM by approximately 3.88%, 4.66%, and 5.31% for Dst, Kp, and AE, respectively. These results demonstrate that parameter-efficient domain adaptation improves aggregate forecasting accuracy across all three indices.

The combined training objective achieves the lowest aggregate MAE for each index, but its additional improvement over MAE-only adaptation is small (approximately 0.60%, 0.15%, and 0.04%, respectively). Statistical significance has not been established.

The matched results above are calculated directly from the saved prediction arrays in Notebook 4 and supersede the preliminary LoRA metrics for the final comparison.

#### Qualitative Forecast Comparison

![Comparative Forecasts](results/figures/comparative_forecast.png)

The figure shows the first five consecutive 24-hour forecast windows for each index on a common elapsed-time scale. Vertical dotted lines identify forecast boundaries; the plotted sequences are not single 120-hour forecasts.

- **Dst:** Domain adaptation corrects some of the zero-shot model's overestimation but retains a similar trajectory, failing to capture the major negative excursion during the initial 24 hours.
- **Kp:** The TimesFM configurations exhibit similar trajectories, with relatively small differences in predicted values.
- **AE:** All TimesFM configurations substantially underestimate rapid fluctuations in the displayed windows despite outperforming persistence in aggregate MAE.

These qualitative observations suggest that improved pointwise accuracy does not necessarily imply improved temporal structure preservation. First-order difference supervision does not visibly resolve oversmoothing in these examples. A dedicated TGSI evaluation remains necessary to quantify structural fidelity across the test set.

These qualitative observations suggest that improved pointwise accuracy does not necessarily imply improved temporal structure preservation. First-order difference supervision does not visibly resolve oversmoothing in these examples.

#### Temporal Structure Preservation

Temporal structure preservation is evaluated using an independently implemented version of the Time Series Geometric Structure Index (TGSI), proposed by Yu et al. (2025).

TGSI transforms predicted and observed time series into two-dimensional image representations and evaluates their geometric similarity using luminance and covariance similarity components.

The implementation consists of:

- Shared min-max normalization across all forecasting methods and ground truth within each forecast window.
- Spatial mapping of normalized observations onto a two-dimensional image.
- Vertical exponential intensity expansion.
- Luminance similarity calculation.
- Vertical average pooling before covariance similarity calculation.
- Calculation of TGSI as the product of luminance and covariance similarity.

The following image transformation parameters are used:

| Parameter | Value |
|---|---|
| Image height | 100 pixels |
| Image width | Number of forecast observations |
| Intensity decay function | Exponential |
| Decay coefficient | 1.0 |
| Vertical downsampling factor | 2 |
| Temporal downsampling | None |
| Pixel intensity range | [0, 1] |

TGSI is calculated independently for each 24-hour forecast window and averaged across the held-out test set.

#### TGSI Implementation Validation

The implementation is evaluated using controlled transformations of a ground-truth sequence.

| Validation Test | Observed Behavior |
|---|---|
| Identical sequences | TGSI = 1.0 |
| Increasing amplitude offsets | Progressively decreasing TGSI |
| Reversed temporal sequence | TGSI approximately 0.1281 |

These tests demonstrate that the implementation responds to both amplitude discrepancies and changes in temporal arrangement.

#### Mean TGSI Results

Higher TGSI indicates greater geometric similarity.

| Index | Persistence | Zero-Shot | LoRA (MAE) | LoRA (Combined) |
|---|---:|---:|---:|---:|
| Dst | **0.065083** | 0.047224 | 0.047799 | 0.047455 |
| Kp | **0.151375** | 0.038332 | 0.042555 | 0.043498 |
| AE | **0.133168** | 0.122218 | 0.129725 | 0.128069 |

Both LoRA configurations improve mean TGSI relative to zero-shot TimesFM across all three geomagnetic indices.

However, incorporating first-order difference loss does not consistently improve geometric similarity relative to conventional MAE-based adaptation. The combined objective achieves higher TGSI for Kp but slightly lower scores for Dst and AE.

Persistence achieves the highest mean TGSI across all three indices, despite exhibiting inferior MAE performance.

These results demonstrate a disagreement between pointwise forecasting accuracy and geometric similarity under the implemented metric. Improvements in MAE do not necessarily correspond to improvements in TGSI.

The experimental results do not establish that incorporating first-order difference loss consistently improves temporal structure preservation.

#### TGSI Limitations

The TGSI implementation follows the conceptual formulation presented by Yu et al. (2025), with independently selected image transformation and downsampling parameters.

The normalization convention, image resolution, exponential intensity decay, and vertical average pooling configuration represent implementation choices.

Exact numerical equivalence to the original authors' implementation has not been established.

Sensitivity to alternative image transformation parameters has not been systematically evaluated. Consequently, the reported TGSI results should be interpreted within the context of the selected configuration.

The unexpectedly strong performance of persistence also warrants further investigation into how the metric responds to relatively constant forecasts and varying geomagnetic activity.

### Evaluation Metrics

The experiments use three complementary evaluation metrics:

- **Mean Absolute Error (MAE):** Average absolute difference between forecasts and observed values.
- **Relative MAE Improvement:** Percentage reduction in MAE compared with persistence.
- **Time Series Geometric Structure Index (TGSI):** An image-based metric proposed by Yu et al. (2025) that evaluates geometric similarity between predicted and observed time series.

MAE and relative MAE improvement quantify pointwise forecasting accuracy, while TGSI provides an additional perspective on temporal structure preservation.

All comparative metrics are calculated using identical held-out forecasting windows across the four forecasting methods.

## Summary of Findings

The completed experiments establish the following observations:

1. **Zero-Shot Transferability:** TimesFM 2.5 achieves lower MAE than persistence across all three geomagnetic indices without domain-specific training.

2. **Historical Context-Length Sensitivity:** Increasing historical context improves zero-shot forecasting accuracy, with the 720-hour context achieving the lowest MAE among the evaluated configurations.

3. **Parameter-Efficient Domain Adaptation:** LoRA fine-tuning improves forecasting accuracy across all three indices while updating approximately 0.7034% of the model parameters.

4. **Alternative Training Objectives:** Incorporating first-order difference loss produces marginal additional improvements in MAE but does not consistently improve geometric similarity relative to MAE-only adaptation.

5. **Temporal Structure Preservation:** Both LoRA configurations improve TGSI relative to zero-shot forecasting. However, persistence achieves the highest TGSI under the implemented metric despite its inferior MAE.

6. **Limitations of Numerical Accuracy:** Qualitative forecast comparisons reveal continued oversmoothing and difficulty reproducing rapid geomagnetic fluctuations, demonstrating that lower aggregate forecasting error does not necessarily imply accurate reproduction of temporal dynamics.

Overall, the results support the effectiveness of parameter-efficient domain adaptation for improving geomagnetic forecasting accuracy. However, the experiments do not establish that first-order difference supervision consistently improves temporal structure preservation.

## Repository Structure

| Notebook | Purpose |
|---|---|
| `01_data_preparation_preprocessing.ipynb` | Data acquisition, inspection, and preprocessing |
| `02_zero_shot_evaluation.ipynb` | Persistence baseline, zero-shot forecasting, and context-length sensitivity |
| `03_lora_training.ipynb` | Domain-specific adaptation, alternative training objectives, and preliminary evaluation |
| `04_comparative_evaluation.ipynb` | Matched held-out MAE evaluation, comparative visualization, TGSI implementation, validation, and temporal structure analysis |

## Project Status

**Status: Experimental Development and Evaluation Completed; Research Paper Pending**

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
- [x] Compare all forecasting methods on identical held-out windows
- [x] Generate comparative forecast visualizations
- [x] Implement TGSI evaluation
- [x] Conduct TGSI implementation sanity checks
- [x] Analyze temporal structure preservation
- [ ] Complete final research paper

## Reproducibility

The repository includes saved zero-shot and LoRA forecasting outputs in compressed NumPy (`.npz`) format, containing model predictions and corresponding targets.

LoRA experimental outputs additionally include training histories, validation histories, best validation performance, selected epochs, and held-out evaluation metrics.

Trained LoRA adapters are stored separately from the pretrained model using PEFT and the Safetensors format.

Context-length experiment results are stored in JSON format.

Matched held-out zero-shot predictions and targets are stored separately in `results/comparative/` as `{index}_zero_shot_test.npz`. Notebook 4 reconstructs the chronological test windows, verifies target alignment, and calculates persistence and comparative MAE. Saved predictions allow the matched evaluation to be reproduced without repeating model training or inference.

The experiments use the pretrained TimesFM 2.5 model, PyTorch, Hugging Face Transformers, and PEFT.

Training was performed on an NVIDIA GeForce RTX 5070 Ti with 16 GB of VRAM.

Notebook 4 additionally implements TGSI evaluation directly from the matched held-out forecasting outputs. Shared normalization bounds are calculated independently for each forecast window across all four forecasting methods and their common ground truth.

Individual TGSI scores, means, and standard deviations are computed for each forecasting method and geomagnetic index. The evaluation can be reproduced using the existing saved forecasts without additional model training or inference.

## References

- [TimesFM — Google Research](https://github.com/google-research/timesfm)
- [TimesFM 2.5 — Hugging Face](https://huggingface.co/google/timesfm-2.5-200m-transformers)
- [Yu et al. (2025) — Towards Measuring and Modeling Geometric Structures in Time Series Forecasting via Image Modality](https://doi.org/10.1145/3746027.3754794) (ACM Multimedia 2025) — [arXiv](https://arxiv.org/abs/2507.23253)

### Geomagnetic Data Sources

- [World Data Center for Geomagnetism, Kyoto](https://wdc.kugi.kyoto-u.ac.jp/wdc/Sec3.html)
- World Data Center for Geomagnetism, Kyoto, et al. (2015). [Geomagnetic Dst Index](https://doi.org/10.17593/14515-74000).
- World Data Center for Geomagnetism, Kyoto, et al. (2015). [Geomagnetic AE Index](https://doi.org/10.17593/15031-54800).
- Matzka et al. (2021). [The Geomagnetic Kp Index and Derived Indices of Geomagnetic Activity](https://doi.org/10.1029/2020SW002641). Space Weather.