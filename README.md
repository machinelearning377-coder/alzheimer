# A Two-Stage Fairness-Aware Multimodal Learning Framework for Neurological Representation and APOE ε4 Carrier-Status Prediction

This repository contains the research implementation accompanying the study **“A Two-Stage Fairness-Aware Multimodal Learning Framework for Neurological Representation and APOE ε4 Carrier-Status Prediction.”** The framework transfers disease-informed EEG representations into a missing-modality-aware multimodal model and applies fairness-aware low-rank adaptation (FairLoRA) for APOE ε4 carrier-status prediction.

**Repository:** https://github.com/machinelearning377-coder/alzheimer  
**Primary contact:** Syed Affan Hashmi — affanhashmi666@gmail.com

> **Research-use notice.** This code is intended for research and reproducibility. It is not a medical device, diagnostic service, or substitute for professional clinical assessment. Reported results should not be interpreted as evidence of clinical readiness.

## Framework overview

The method is organized into two sequential learning stages:

1. **Stage 1 — disease-informed EEG representation learning.** A lightweight TSLANet-style encoder learns to distinguish Alzheimer's disease (AD), frontotemporal dementia (FTD), and healthy controls from resting-state EEG. Its learned encoder is then frozen and transferred to Stage 2.
2. **Stage 2 — multimodal APOE ε4 carrier-status prediction.** Transferred EEG descriptors are integrated with temporally ordered 4D fMRI features, cognitive-genetic measurements, and hematological variables. Learned missing-modality tokens and modality-availability indicators allow the fusion model to handle incomplete acquisitions. FairLoRA then adapts the modality projections and classifier using low-rank updates and an age-/sex-conditioned fairness regularizer.

The fMRI branch uses a 3D spatial encoder and a temporal Transformer over 12 ordered volumes. Spatial-temporal Grad-CAM is used to generate qualitative attribution maps for selected predictions.

### Overall two-stage framework

<p align="center">
  <img src="figures/image1.png" alt="Overall architecture of the two-stage fairness-aware neurological learning framework" width="850">
</p>

### Stage 1: TSLANet-based EEG encoder

<p align="center">
  <img src="figures/image2.png" alt="TSLANet-based EEG encoder architecture and Stage 1 training configuration" width="850">
</p>

### Stage 2: missing-modality-aware multimodal fusion and FairLoRA

<p align="center">
  <img src="figures/image3.png" alt="Stage 2 multimodal architecture for APOE epsilon-4 carrier-status prediction" width="950">
</p>

## Datasets

The experiments use the following publicly available OpenNeuro datasets:

| Dataset | Use in this study | Cohort described in the manuscript |
|---|---|---:|
| [OpenNeuro ds004504](https://openneuro.org/datasets/ds004504/versions/1.0.6) | Resting-state EEG for Stage 1 (AD, FTD, and healthy controls) | 88 participants |
| [OpenNeuro ds004796](https://openneuro.org/datasets/ds004796) | PEARL-Neuro multimodal cohort for Stage 2 | 192 participants |

The download script retrieves the public dataset files from the OpenNeuro S3 endpoint. For ds004796, it requests the metadata and selected EEG, fMRI, field-map, and related files required by the pipeline. The preprocessing implementation expects 69 resting-state anterior-to-posterior (AP) fMRI acquisitions with the dimensions specified in the source code. The scripts validate key cohort counts and expected data structures before proceeding.

**Please follow the data-use terms and citation requirements of OpenNeuro and the original dataset contributors.** Raw participant data are not included in this repository and should not be committed to GitHub.

## Repository contents

```text
alzheimer/
├── dataset_download.py       # Downloads and verifies the public OpenNeuro datasets
├── preprocessing.py          # EEG/fMRI preprocessing, participant splits, and feature preparation
├── stage1_training.py        # Stage 1: TSLANet-based EEG representation learning
├── stage2_training.py        # Stage 2: multimodal fusion and FairLoRA adaptation
├── evaluation.py             # Participant-level metrics, plots, and Grad-CAM evaluation
├── requirements.txt          # Python dependencies
├── README.md                 # Project and reproduction guide
└── figures/
    ├── image1.png             # Overall framework diagram
    ├── image2.png             # Stage 1 EEG encoder diagram
    ├── image3.png             # Stage 2 multimodal architecture diagram
    └── ...                    # Additional manuscript figures
```

## Environment

The experimental environment reported in the manuscript is:

| Component | Configuration |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA L4 (22.03 GB reported GPU memory) |
| Deep-learning framework | PyTorch 2.11.0+cu130 |
| CUDA | 13.0 |
| Random seed | 42 |

Stage 1 and Stage 2 training scripts require a CUDA-enabled GPU. The evaluation script can select CUDA when available and otherwise uses CPU, although evaluation with the full multimodal dataset can be resource-intensive. A Google Colab GPU runtime comparable to the reported NVIDIA L4 setup is recommended.

## Installation and reproduction

### 1. Clone the repository

```bash
git clone https://github.com/machinelearning377-coder/alzheimer.git
cd alzheimer
```

### 2. Install the dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `torch==2.11.0` requirement identifies the framework version reported in the manuscript. For GPU training, make sure that the installed PyTorch build is compatible with the machine's CUDA driver. In the reported experiment, the build was `2.11.0+cu130`. Use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) when installing PyTorch outside an environment where the required CUDA build is already available.

The dataset downloader uses the AWS CLI (`aws s3 sync`) to retrieve public OpenNeuro files. The `awscli` package is therefore included in `requirements.txt`.

### 3. Choose the project data directory

By default, the scripts store datasets, caches, checkpoints, and results in:

```text
/content/drive/MyDrive/AD_FTD_Multimodal_FairLoRA_Project
```

When run in Google Colab, the code attempts to mount Google Drive automatically. To use a different writable directory, set `FAIRLORA_ROOT` **before launching each script**. For example:

```bash
export FAIRLORA_ROOT="/path/to/AD_FTD_Multimodal_FairLoRA_Project"
```

On Windows PowerShell, use:

```powershell
$env:FAIRLORA_ROOT = "D:\AD_FTD_Multimodal_FairLoRA_Project"
```

Use the same `FAIRLORA_ROOT` value for every stage so that downloaded data, preprocessing outputs, splits, and checkpoints remain in the same project directory.

### 4. Download and verify the datasets

```bash
python dataset_download.py
```

This script downloads ds004504 and the selected ds004796 files, then checks the expected participant metadata. An internet connection and sufficient storage are required.

### 5. Preprocess the data

```bash
python preprocessing.py
```

This step prepares the lightly processed 4D fMRI files, participant-disjoint training/validation splits, cached EEG windows, and Stage 2 structured features. It also checks expected input dimensions and feature counts.

### 6. Train Stage 1

```bash
python stage1_training.py
```

Stage 1 trains the EEG encoder for 30 epochs using 19 EEG channels, 10-second windows sampled at 250 Hz, and a 5-second window step. The script saves the best checkpoint and a frozen EEG encoder for transfer to Stage 2.

### 7. Train Stage 2 and FairLoRA

```bash
python stage2_training.py
```

Stage 2 first performs a 10-epoch multimodal warm-up, followed by 20 epochs of FairLoRA adaptation. The training process uses the Stage 1 encoder checkpoint, so Stage 1 must finish successfully before Stage 2 is started. The script also generates spatial-temporal Grad-CAM outputs for eligible validation participants with available fMRI.

### 8. Evaluate the saved models

```bash
python evaluation.py
```

The evaluation script loads the default Stage 1 and Stage 2 checkpoints, computes participant-level classification and fairness metrics, and writes figures and tables to the evaluation output directory. Optional arguments are available for alternative checkpoint paths, training histories, baseline predictions, and skipping sample or Grad-CAM visualizations:

```bash
python evaluation.py --help
```

## Main implementation details

| Component | Implementation described in the manuscript / code |
|---|---|
| Stage 1 input | 19 EEG channels; 2,500 samples per window (10 seconds at 250 Hz) |
| Stage 1 labels | AD, FTD, and healthy control |
| Stage 1 encoder | TSLANet-style model with adaptive spectral and interactive convolution blocks |
| EEG window step | 5 seconds |
| Stage 2 modalities | Transferred EEG, 4D fMRI, cognitive-genetic features, and hematological features |
| fMRI temporal sampling | 12 ordered volumes from the retained 550-volume sequence |
| Missing-modality handling | Availability indicators, learned missingness tokens, and training-time modality dropout |
| FairLoRA | Rank 8, scaling factor 16, fairness coefficient 0.10 |
| Stage 2 model size | 619,562 parameters; 10,024 trainable during FairLoRA (approximately 1.62%) |
| Fairness attributes | Sex and age group |
| Model interpretation | Spatial-temporal Grad-CAM for the fMRI branch |

## Reported validation results

The following values are transcribed from the manuscript. They are **validation-partition results**, not results from an independent external test cohort.

### Stage 1 — EEG classification

| Metric | Reported result |
|---|---:|
| Accuracy | 88.89% |
| Macro precision | 88.57% |
| Macro recall | 88.57% |
| Macro F1-score | 88.21% |
| Macro AUROC | 91.60% |
| Macro AUPRC | 82.20% |
| Validation participants | 18 |

### Stage 2 — APOE ε4 carrier-status prediction

| Metric | Reported result |
|---|---:|
| Accuracy | 92.68% |
| Precision | 88.89% |
| Recall / sensitivity | 80.00% |
| F1-score | 84.21% |
| Specificity | 96.77% |
| Balanced accuracy | 88.39% |
| Validation participants | 41 |

### Stage 2 — reported demographic score gaps

| Fairness measure | Sex | Age group |
|---|---:|---:|
| Demographic parity gap | 0.083 | 0.062 |
| Equal opportunity gap | 0.091 | 0.080 |
| Equalized-odds-related gap | 0.095 | 0.085 |

The Stage 1 split contains 70 training and 18 validation participants. The Stage 2 split contains 151 training and 41 validation participants. Participant identities are kept disjoint between each stage's training and validation partitions. The reported Stage 2 confusion matrix corresponds to 30 true negatives, 1 false positive, 2 false negatives, and 8 true positives.

## Generated outputs

The scripts save their generated files below `FAIRLORA_ROOT`, rather than inside the Git repository. Key locations include:

```text
01_data/
  raw/                         # Downloaded OpenNeuro files
  preprocessed/                # EEG cache and preprocessed 4D fMRI
02_audits/                     # fMRI preprocessing manifests and quality-control records
04_splits/                     # Participant-level train/validation split files
06_models/                     # Stage 1 and Stage 2 checkpoints
07_results/                    # Evaluation tables, plots, and Grad-CAM outputs
```

Checkpoint and evaluation filenames are defined in the corresponding Python scripts. Keep the generated checkpoints and split files together with the same project data directory when reproducing the experiment.

## Reproducibility notes and limitations

- The reported partitions are participant-disjoint train/validation splits; the metrics above should not be described as independent external-test performance.
- Stage 2 has 192 participants overall and 41 participants in its validation partition. The cohort size should be considered when interpreting performance and subgroup fairness estimates.
- PEARL-Neuro contains incomplete modality acquisitions. The model uses modality availability and learned missingness representations rather than assuming every participant has every input.
- The 10,024 trainable-parameter count refers to the Stage 2 network during FairLoRA adaptation and excludes the separately frozen Stage 1 EEG encoder, as stated in the manuscript.
- Exact numerical results may vary with library versions, CUDA runtime, hardware, dataset release, or changes to the preprocessing and training code.
- The repository does not contain the raw datasets or trained checkpoints. These are generated or downloaded when the pipeline is run.

## Citation

When using this code, please cite the associated manuscript:

> Syed Affan Hashmi, Hafiz Shouzib Wasif, and Muhammad Arslan. *A Two-Stage Fairness-Aware Multimodal Learning Framework for Neurological Representation and APOE ε4 Carrier-Status Prediction.*

A DOI or formal publication reference should be added here when one is assigned.

## Code and data availability

- **Source code:** [https://github.com/machinelearning377-coder/alzheimer](https://github.com/machinelearning377-coder/alzheimer)
- **OpenNeuro ds004504:** [https://openneuro.org/datasets/ds004504/versions/1.0.6](https://openneuro.org/datasets/ds004504/versions/1.0.6)
- **OpenNeuro ds004796 (PEARL-Neuro):** [https://openneuro.org/datasets/ds004796](https://openneuro.org/datasets/ds004796)

## Contact

For questions about the implementation, please contact **Syed Affan Hashmi** at [affanhashmi666@gmail.com](mailto:affanhashmi666@gmail.com).
