# 🧠 CogniFusion
### Multimodal Early-Fusion Research Pipeline for Alzheimer's Prediction (Speech · EEG · MRI · Tabular)

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Colab](https://img.shields.io/badge/Runtime-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![Status](https://img.shields.io/badge/Status-Research%20%2F%20Experimental-orange.svg)](#-current-boundaries)

> **Note:** No project name was given in the source material, so I've used **CogniFusion** as a working title — swap it for whatever you'd like the repo to be called.

This repository is centered on **one implementation file, `multimodal_early_fusion.py`** — a Colab-oriented Python workflow for exploring and combining four Alzheimer's-related modalities:

- 🗣️ **Speech**
- 🧠 **EEG**
- 🩻 **MRI images**
- 📋 **Tabular Alzheimer's prediction data**

The central modeling idea is early fusion: each modality is transformed into an embedding, the embeddings are aligned, and a fusion model predicts a binary healthy-versus-demented outcome.

`multimodal_early_fusion.py` is a **Colab-oriented, top-level Python workflow**. The file downloads datasets, preprocesses each modality, extracts fixed-size embeddings, aligns modality samples, and experiments with several early-fusion model designs. The final sections include multilayer perceptron, transformer, gated transformer, and hierarchical cross-modal fusion variants.

The file is an **executable notebook export rather than a packaged Python module**. Its statements run in order, depend on files written under `/content`, and include Google Colab shell commands such as `!kaggle`, `!pip`, `!mkdir`, and `!mv`.

The repository does **not** establish a packaged application, command-line entrypoint, production inference service, dataset snapshot, test suite, or deployment surface. The source is primarily an experimental notebook export containing acquisition, preprocessing, feature extraction, fusion-model variants, training loops, evaluation, and visualization code.

---

## 📑 Table of Contents

- [Repository Mental Model](#-repository-mental-model)
- [Primary Source Landmark](#-primary-source-landmark)
- [Data Sources and Modalities](#-data-sources-and-modalities)
  - [Dataset Acquisition](#dataset-acquisition)
  - [Speech](#-speech)
  - [EEG](#-eeg)
  - [MRI](#-mri)
  - [Tabular Data](#-tabular-data)
- [Early-Fusion Contract & Embedding Alignment](#-early-fusion-contract--embedding-alignment)
- [Fusion Model Families](#-fusion-model-families)
- [MRI Dataset Abstraction](#️-mri-dataset-abstraction)
- [Loss Functions](#-loss-functions)
- [Training and Evaluation Flow](#️-training-and-evaluation-flow)
- [Evaluation and Interpretation](#-evaluation-and-interpretation)
- [Current Boundaries](#-current-boundaries)
- [Source-Backed Execution Issues](#️-source-backed-execution-issues)
- [First Contribution Landmarks](#-first-contribution-landmarks)
- [Glossary](#-glossary)

---

## 🗺️ Repository Mental Model

`multimodal_early_fusion.py` contains notebook-style Colab commands such as `files.upload()`, shell commands beginning with `!`, and paths rooted at `/content`. Treat it as an **executable research workflow rather than a conventional importable Python package**.

The implementation follows this broad progression:

1. Configure Kaggle access in Google Colab.
2. Download and extract four external datasets.
3. Inspect speech, EEG, MRI, and tabular samples.
4. Preprocess each modality into numerical or image-ready representations.
5. Extract modality-specific embeddings, generally targeting 128 dimensions.
6. Align modality samples and labels.
7. Concatenate or otherwise combine the embeddings.
8. Train and evaluate several binary fusion architectures.
9. Produce classification metrics and modality-importance visualizations.

The diagram below represents the source-backed conceptual flow. **It should not be read as a production pipeline** — dataset acquisition, preprocessing, training, and evaluation are all embedded in the same large source file.

```mermaid
flowchart TD
    K["Configure Kaggle access in Colab"] --> D["Download & extract 4 datasets"]
    D --> S["Speech preprocessing"]
    D --> E["EEG preprocessing"]
    D --> M["MRI preprocessing"]
    D --> T["Tabular preprocessing"]

    S --> SE["Speech embedding MLP to 128d"]
    E --> EE["EEG embedding MLP to 128d"]
    M --> ME["MRI ResNet18 extractor 512d to 128d"]
    T --> TE["Tabular embedding MLP to 128d"]

    SE --> AL["Align modality samples and labels
EEG label count = min_N"]
    EE --> AL
    ME --> AL
    TE --> AL

    AL --> CC["Concatenate embeddings
512-feature vector, 128 x 4"]
    CC --> FM["Train and evaluate fusion model variant"]
    FM --> EV["Metrics plus modality-importance visualization"]
```

The staged pipeline, restated end-to-end:

1. Download and inspect speech, EEG, MRI, and tabular datasets.
2. Preprocess each modality into cleaned numeric or image data.
3. Extract embeddings, generally targeting 128 dimensions per modality.
4. Load the saved embeddings from `.pt` files.
5. Convert MRI labels from four classes to binary labels where required.
6. Balance or proportionally sample modalities to a common sample count.
7. Use EEG labels as the binary fusion target.
8. Concatenate or stack the four modality embeddings.
9. Train and evaluate one of several fusion models.

The repository contains **only `multimodal_early_fusion.py`** for this implementation. There is no separate command-line entrypoint, configuration module, dataset loader package, or test suite. Running the file outside the intended Colab environment requires adapting its notebook-specific statements and `/content` paths.

---

## 📄 Primary Source Landmark

### `multimodal_early_fusion.py`

Open this file first when onboarding. Its sections are organized as **notebook steps rather than independent modules**:

1. Kaggle API setup and dataset download
2. Sample inspection
3. Speech preprocessing
4. EEG preprocessing
5. MRI preprocessing
6. Tabular preprocessing
7. Speech, EEG, MRI, and tabular feature extraction
8. Binary MLP fusion
9. Transformer-based fusion
10. Dynamic modality gating
11. Hierarchical and cross-modal fusion
12. Metrics and visualization

The file also contains **repeated experimental variants**. Several classes and training functions are defined more than once with different configurations. A newcomer should therefore read the surrounding execution block, not only a class declaration, before treating a model as the active approach.

---

## 🔬 Data Sources and Modalities

### Dataset Acquisition

The helper function `download_and_extract` downloads a Kaggle dataset into a subdirectory of `/content/kaggle_datasets`, extracts ZIP files, removes the archives, prints the extracted file count, and returns the resulting path.

The active dataset assignments are:

| Modality | Kaggle Dataset | Local Directory |
|---|---|---|
| Speech | `programmer3/federated-alzheimers-speech-dataset` | `Speech_Dataset` |
| EEG | `yosftag/open-nuro-dataset` | `EEG_Dataset` |
| MRI | `ninadaithal/imagesoasis` | `MRI_Images` |
| Tabular | `ankushpanday1/alzheimers-prediction-dataset-global` | `Alzheimers_Data` |

The workflow expects a Kaggle credential upload through `google.colab.files.upload`, followed by creation of the Kaggle credentials file and a Kaggle CLI search.

---

### 🗣️ Speech

The workflow downloads the `programmer3/federated-alzheimers-speech-dataset` dataset into `Speech_Dataset`.

**Speech preprocessing:**

1. Loads `addetector_dataset.csv`.
2. Separates the label column from the remaining 65 numerical feature columns.
3. Fits `StandardScaler` to the feature columns.
4. Removes rows where any standardized feature has an absolute z-score greater than 3.
5. Reattaches the labels.
6. Saves the cleaned result.
7. Prints the label distribution.

**Speech embedding extractor architecture:**

```python
nn.Linear(X_speech.shape[1], 256)
nn.ReLU()
nn.Dropout(0.3)
nn.Linear(256, 128)
```

The extracted speech representation uses this MLP with a 128-dimensional output. The MLP is placed in evaluation mode and used under `torch.no_grad()` to produce the 128-dimensional speech embeddings, which are saved to a `.pt` file.

---

### 🧠 EEG

The workflow downloads the `yosftag/open-nuro-dataset` dataset into `EEG_Dataset`.

EEG preprocessing operates on `.set` files below `dataset/derivatives`, searched at `/content/kaggle_datasets/EEG_Dataset/dataset/derivatives`. The source:

- Uses filename-derived subject identifiers.
- Assigns **label 1** to subject numbers **1 through 59** and **label 0** to subject numbers **60 through 88 (60 onward)**.
- Expects **19 channels**.
- Applies a **50 Hz notch filter**.
- Attempts average EEG re-referencing (and projection application).
- Resamples to **128 Hz** (`sfreq_target = 128`).
- Computes Welch power spectral density (PSD) from **1 Hz to 45 Hz**.
- Calculates mean power in the **delta (1–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), and beta (13–30 Hz)** bands.
- Produces **76 features** from four bands across 19 channels (19 channels × 4 bands).
- Skips files shorter than `min_duration` = 10.0 seconds.
- Loads files using `mne.io.read_raw_eeglab` and sets all channels to type `eeg`.
- Standardizes the extracted features.
- Writes the processed feature file and label file.

**EEG embedding extractor architecture:**

```python
nn.Linear(X_eeg.shape[1], 128)
nn.ReLU()
nn.Dropout(0.2)
nn.Linear(128, 128)
```

The EEG feature extractor maps the processed 76-dimensional features to 128-dimensional embeddings. The resulting tensors are saved to a `.pt` file.

---

### 🩻 MRI

The workflow downloads the `ninadaithal/imagesoasis` dataset into `MRI_Images`.

The MRI path is expected to contain a `Data` folder and class folders, read from `/content/kaggle_datasets/MRI_Images/Data`, including:

- Non Demented
- Very mild Dementia
- Mild Dementia
- Moderate Dementia

The source contains **both binary and four-class labeling paths**:

- **Binary labeling** maps `Non Demented` → `0` and all dementia classes → `1`.
- **Four-class labeling** maps the classes to `0` (Non Demented), `1` (Very mild Dementia), `2` (Mild Dementia), and `3` (Moderate Dementia).

**Image transform pipeline:**

1. Converts RGB images to grayscale through `to_grayscale`.
2. Resizes images to **224 × 224**.
3. Applies **CLAHE** with `clip_limit=2.0` and `tile_grid_size=(8, 8)`.
4. Normalizes grayscale pixel values.
5. Applies horizontal flipping with probability 0.5.
6. Applies rotation with limit 10 and probability 0.3.
7. Converts the result with `ToTensorV2`.

`MRIDataset` repeats a single grayscale channel to three channels for CNN/ResNet-18 compatibility.

**MRI embedding extraction:**

The initial (binary) MRI extractor uses `models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)`, replaces `resnet.fc` (the classifier) with `nn.Identity()`, and produces **512-dimensional embeddings**.

A later four-class MRI path extracts patient identifiers with `parse_patient_id`, processes images in chunks, optionally averages embeddings by patient, and projects the 512-dimensional embeddings to **128 dimensions** when `project_to_128d` is true. Saved artifacts include the raw embeddings file and the patient-aggregated / projected embeddings file.

---

### 📋 Tabular Data

The workflow downloads the `ankushpanday1/alzheimers-prediction-dataset-global` dataset into `Alzheimers_Data`.

**Tabular preprocessing:**

1. Converts `Alzheimer's Diagnosis` string values (e.g. `Yes` / `No`) to binary values.
2. Converts `Genetic Risk Factor (APOE-ε4 allele)` values to binary values.
3. Imputes numerical and ordinal fields with the median.
4. Imputes categorical fields with the most frequent value.
5. Applies one-hot encoding to categorical fields with `pd.get_dummies`.
6. Standardizes numerical and ordinal fields.
7. Clips standardized values to three standard deviations.
8. Adds `Age_BMI_Interaction` when both `Age` and `BMI` are present.
9. Retains numeric columns and drops remaining missing rows.
10. Saves the processed dataframe and the fitted scaler.

**Tabular embedding extractor architecture:**

```python
nn.Linear(X_tab.shape[1], 256)
nn.ReLU()
nn.Dropout(0.3)
nn.Linear(256, 128)
```

The tabular feature extractor produces 128-dimensional embeddings, saved to a `.pt` file.

---

## 🔗 Early-Fusion Contract & Embedding Alignment

The main fusion paths expect **four modality tensors**:

- `speech`
- `eeg`
- `mri`
- `tabular`

The principal binary fusion variants assume each input has **128 features**. The four representations are concatenated into a **512-feature vector** before prediction:

```python
input_dim = 128 * 4
```

**Alignment logic (`load_embeddings`):**

The binary fusion workflow loads four saved embedding dictionaries, each expected to contain `embeddings` and `labels`.

- The source aligns the modalities by using the **EEG label count as `min_N`**.
- **Tabular data** is balanced with `balance_tabular`, which samples 400 negative examples and repeats positive indices until it reaches 400 positive examples.
- **Speech, MRI, and tabular** representations are then proportionally sampled (`proportional_sample`) down to `min_N`.
- **EEG** representation is used directly.
- **MRI labels** are converted to binary: `mri_y_binary = (mri_y > 0).long()`
- The final binary target is assigned directly from EEG labels: `fused_y = eeg_y_sub`

> ⚠️ **Important caveat:** The source aligns datasets by **tensor length and sampling**, not by a demonstrated shared patient identifier across all four modalities. The implementation therefore proves *shape alignment*, but it does **not** establish cross-modality, patient-level identity matching. Equal tensor lengths do not prove cross-modal patient correspondence.

---

## 🧩 Fusion Model Families

All classes below live in `multimodal_early_fusion.py`.

### Binary Fusion MLP

- **`__init__`** — Builds the classifier with default `input_dim=128*4` and `dropout=0.4`.
- **`forward`** — Concatenates speech, eeg, mri, and tabular along dimension 1 and returns one output logit.

Classifier layers:

```python
nn.Linear(input_dim, 256)
nn.ReLU()
nn.Dropout(dropout)
nn.Linear(256, 128)
nn.ReLU()
nn.Dropout(dropout / 2)
nn.Linear(128, 1)
```

Trained with `FocalLossSmoothed`, `AdamW`, cosine annealing, weighted sampling, and five-fold cross-validation.

### Deeper Fusion MLP

- **`__init__`** — Configures the dense layers, residual projection, and dropout with default `input_dim=128*4` and `dropout=0.2`.
- **`forward`** — Concatenates the four modality embeddings, applies the deeper network, adds the residual projection, and returns one logit.

Main path: `512 → 512 → 256 → 128 → 1`. The residual path maps the 512-dimensional concatenation directly to 128 units before it is added to the main path.

Trained with `WeightedFocalLoss`, modality augmentation through `advanced_augment`, cross-validation, full-data ensembles, and an SWA (stochastic weight averaging) model.

### Multimodal Fusion Transformer

- **`__init__`** — Configures the transformer encoder, classification token, normalization, and prediction layers.
- **`forward`** — Stacks the four modality embeddings as tokens, prepends the classification token, encodes the sequence, pools the class-token representation, and returns one logit.

Config: `num_heads=4`, `num_layers=2`, `dropout=0.2`. The input sequence contains five tokens: the class token plus four modality tokens.

### Dynamic Gated Multimodal Fusion + Modality Gate

**Modality Gate**
- **`__init__`** — Builds a network from `emb_dim * num_modalities` → `hidden_dim` → `num_modalities`, followed by `nn.Sigmoid`.
- **`forward`** — Flattens the modality tensor, computes gate values, expands them across embedding features, and returns gated modalities with the gate values.

**Dynamic Gated Multimodal Fusion**
- **`__init__`** — Creates `ModalityGate`, a learned class token, a transformer encoder, normalization, and a classifier.
- **`forward`** — Stacks the modalities, applies learned modality weights/gates, prepends the class token, encodes the gated sequence, and returns a logit together with gate weights.

Default config: `emb_dim=128`, `num_modalities=4`, `num_heads=4`, `num_layers=3`, `dropout=0.4`.

### Hierarchical Modality Gate + Cross-Modal Transformer Layer + Enhanced Fusion Model

**Hierarchical Modality Gate**
- **`__init__`** — Configures the modality gate and `feature_gates` parameter.
- **`forward`** — Computes modality weights, applies sigmoid feature weights, multiplies both with the modality tensor, and returns feature- and modality-gated embeddings together with modality weights.

**Cross-Modal Transformer Layer**
- **`__init__`** — Creates `self_attn`, `cross_attn`, three normalization layers, and the feed-forward sequence.
- **`forward`** — Applies self-attention, cross-attention, and the feed-forward block with residual connections. Both attention modules use `nn.MultiheadAttention` with `batch_first=True`.

**Enhanced Fusion Model**
- **`__init__`** — Creates `HierarchicalModalityGate`, a learned class token, cross-modal layers, normalization, and the final classifier.
- **`forward`** — Gates the modality tokens, processes them through the configured cross-modal transformer layers, pools the class token, and returns a prediction logit with gate weights.

Default config: `emb_dim=128`, `num_modalities=4`, `num_layers=3`, `num_heads=4`, `dropout=0.4`.

---

## 🖼️ MRI Dataset Abstraction

### `MRIDataset`

- **`__init__`** — Stores the DataFrame and optional transform.
- **`__len__`** — Returns the number of image/dataset rows.
- **`__getitem__`** — Loads an image, converts it to RGB, applies the transform, repeats the grayscale channel to three channels, and returns the image with a `torch.long` label.

---

## 📉 Loss Functions

The source experiments with several binary-loss implementations, all in `multimodal_early_fusion.py`.

### Focal Loss Smoothed
- **`__init__`** — Stores `alpha`, `gamma`, and smoothing parameters.
- **`forward`** — Applies smoothed binary targets, binary cross-entropy with logits, and focal weighting; computes the mean smoothed focal loss.

### Weighted Focal Loss
- **`__init__`** — Stores focal-loss, smoothing, and positive-class weighting parameters.
- **`forward`** — Computes weighted binary cross-entropy with logits and focal scaling from logits and targets.

### Focal Loss
- **`__init__`** — Stores `alpha` and `gamma` (focal-loss parameters).
- **`forward`** — Computes focal loss from binary cross-entropy with logits (mean focal loss).

---

## 🏋️ Training and Evaluation Flow

The most important end-to-end path for a newcomer is the embedding-based binary fusion path. The source does **not** provide a single stable public entrypoint for this sequence — execution proceeds through notebook cells or sequential execution of `multimodal_early_fusion.py`, with intermediate files under `/content`.

The later fusion sections use a **stratified train-validation split based on EEG labels**. The training variants share several behaviors:

- `torch.device('cuda' if torch.cuda.is_available() else 'cpu')` selects the execution device.
- `AdamW` is used for optimization.
- Predictions are produced by applying `torch.sigmoid` to logits.
- Binary predictions use a threshold, commonly **0.5**.
- Metrics include accuracy, F1, balanced accuracy, classification reports, and confusion matrices.
- Some workflows use `WeightedRandomSampler`.
- Some workflows use cosine schedulers or `ReduceLROnPlateau`.
- Several workflows stop after a patience interval when validation F1 stops improving.

**The `EnhancedFusionModel` workflow additionally uses:**

- `mixup_data` for modality-level mixup.
- Gaussian noise with `noise_level = 0.01`.
- Smoothed targets.
- `FocalLoss`.
- `ReduceLROnPlateau`.
- Early stopping with `patience=10`.

The file also defines visualization helpers for modality attention bar plots, radar profiles, confusion matrices, and embedding distributions.

---

## 📊 Evaluation and Interpretation

The fusion experiments report combinations of:

- Accuracy
- F1 score
- Balanced accuracy
- Classification reports
- Confusion matrices
- ROC-derived thresholds

The gated models additionally return **modality weights**. The visualization sections use those weights to produce:

- Average modality-weight plots
- Radar profiles
- Confusion matrices
- Embedding distributions for the first 30 dimensions

The modality labels used by the visualization code are: **Speech, EEG, MRI, Tabular**.

---

## 🚧 Current Boundaries

The source contains training and evaluation code, but it does **not** establish a reproducible repository-level command, packaged runtime, or deployment entrypoint. Running the workflow depends on the Colab environment, external Kaggle datasets, downloaded artifacts, and installed libraries.

The file contains multiple experimental fusion implementations, including `BinaryFusionMLP`, `DeeperFusionMLP`, `MultimodalFusionTransformer`, `DynamicGatedMultimodalFusion`, and `EnhancedFusionModel`. The repository does **not identify one model as a separately packaged production implementation**.

The Alzheimer's prediction task is represented primarily as binary classification. MRI preprocessing also contains a four-class path, but the binary fusion path collapses every MRI label greater than zero into the positive class.

---

## ⚠️ Source-Backed Execution Issues

> These are notable caveats surfaced directly from the source code — read before trusting any reported metric.

- **Untrained embedding extractors:** The modality embedding MLPs (speech, EEG, tabular) are constructed with `.eval()` and used for extraction **without a training loop**. The source therefore extracts outputs from randomly initialized MLP layers unless weights are loaded elsewhere. *Affected file: `multimodal_early_fusion.py`*
- **Untrained MRI projection:** The 512-to-128 MRI projection uses `nn.Linear(512, 128).to(device).eval()` **without a training step or saved projector weights**. The projected MRI representation is therefore produced by an untrained projection. *Affected file: `multimodal_early_fusion.py`*
- **No proven cross-modal patient identity:** The fusion code samples modalities independently and anchors labels to EEG. Equal tensor lengths do **not** prove cross-modal patient correspondence. *Affected file: `multimodal_early_fusion.py`*
- **No single runtime entrypoint:** The file contains multiple successive fusion experiments (`BinaryFusionMLP`, `DeeperFusionMLP`, `MultimodalFusionTransformer`, `DynamicGatedMultimodalFusion`, `EnhancedFusionModel`). The top-level script does not expose a single clearly separated runtime entrypoint for selecting one implementation. *Affected file: `multimodal_early_fusion.py`*

---

## 🚀 First Contribution Landmarks

For a first code change, use the existing section that matches the intended concern:

| To change... | Look here |
|---|---|
| Dataset acquisition or extraction | `download_and_extract` |
| Speech cleaning | Near the `speech_df` preprocessing block |
| EEG signal processing | Near `bands`, `sfreq_target`, and the PSD extraction logic |
| MRI loading or transforms | `MRIDataset` and the MRI transform definitions |
| Tabular encoding | Near `numeric_cols`, `ordinal_cols`, `categorical_cols`, and `binary_cols` |
| Modality representation sizes | The modality-specific embedding extractors |
| Direct concatenation behavior | `BinaryFusionMLP` or `DeeperFusionMLP` |
| Token-based fusion | `MultimodalFusionTransformer` |
| Modality weighting | `ModalityGate` or `HierarchicalModalityGate` |
| Cross-modal processing | `CrossModalTransformerLayer` or `EnhancedFusionModel` |
| Class-imbalance behavior | `FocalLossSmoothed`, `WeightedFocalLoss`, or `FocalLoss` |

Because all of these concerns live in `multimodal_early_fusion.py`, changes should be read together with the surrounding execution cells and the artifacts they consume or produce.

---

## 📖 Glossary

| Term | Definition |
|---|---|
| **Early fusion** | Combining modality representations before the final prediction layer. |
| **Embedding** | A learned or computed fixed-length tensor representing one modality. |
| **Modality** | One of speech, EEG, MRI, or tabular input. |
| **PSD** | Power spectral density, used to derive EEG frequency-band features. |
| **Band power** | Mean EEG PSD over a frequency interval. |
| **Class token** | A learned transformer token whose final representation is used for classification. |
| **Gate weight** | A learned scalar that scales a modality or modality feature group. |
| **Binary collapse** | Conversion of MRI labels 1, 2, and 3 into the positive binary class. |
| **Patient aggregation** | Averaging MRI slice embeddings grouped by the identifier returned by `parse_patient_id`. |
| **Focal loss** | A loss function that downweights easy examples and emphasizes harder examples. |
| **Mixup** | Interpolation of two samples and their labels or features during training. |
| **SWA** | Stochastic weight averaging through `AveragedModel`. |

---

