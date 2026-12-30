# SAR Image Classification & Reinforcement-Learning-Based Active Learning

**An Experimental Framework for SAR Image Classification, Diversity-Aware Sample Acquisition, and PPO-Based Reinforcement Learning**

## Overview

This repository contains an experimental Python/PyTorch implementation exploring Synthetic Aperture Radar (SAR) image classification and Reinforcement-Learning-Based Active Learning (RAL).

The codebase combines deep learning models, feature extraction, diversity-aware sample selection, classifier updating, and a PPO-style reinforcement learning agent operating within a demonstration acquisition environment.

The project is organized into modular components for preprocessing, model training, active learning, reinforcement learning, and evaluation.

> **Important:** This is a standalone demonstration implementation. The PPO agent and policy included here are not the actual trained RL policy or production implementation used in the separate DRDO–CAIR research project. This repository does not claim to reproduce that research implementation or its results.

## Key Components

| Component | Description |
|---|---|
| CNN Classification | Custom CNN architecture for SAR image classification |
| ResNet-18 | Transfer-learning-based image classification |
| Data Preprocessing | Dataset loading, transformations, preparation, and preprocessing audits |
| Feature Extraction | Feature generation for downstream acquisition workflows |
| Active Learning | Acquisition environment and batch selection |
| Diversity Analysis | Diversity metrics and sample-distribution analysis |
| Classifier Updating | Utilities for updating classifiers during acquisition |
| Reinforcement Learning | PPO-style agent, policy, and training implementation for the demo environment |
| Evaluation | Validation utilities, experiment analysis, and component tests |

## Project Architecture

```mermaid
flowchart TD
    A[SAR Image Dataset] --> B[Data Preprocessing]
    B --> C[Image Classification Models]
    C --> D[Feature Extraction]
    D --> E[Active Learning Environment]

    E --> F[State Construction]
    E --> G[Diversity Metrics]

    F --> H[PPO-Based Demo Agent]
    G --> I[Batch Selection]

    H --> I
    I --> J[Sample Acquisition]
    J --> K[Classifier Updating]
    K --> L[Model Evaluation]
```

*The diagram illustrates the conceptual workflow represented by the demonstration codebase, not a verified reproduction of the separate DRDO research pipeline.*

## Repository Structure

```text
SAR-Reinforced-Active-Learning/
│
├── README.md
├── requirements.txt
├── .gitignore
├── PUBLICATION_SCOPE.md
│
└── src/
    ├── models/
    │   ├── custom_cnn.py
    │   └── resnet18.py
    │
    ├── preprocessing/
    │   ├── audit_preprocessing.py
    │   ├── dataset.py
    │   ├── prepare_data.py
    │   └── transforms.py
    │
    ├── ral/
    │   ├── acquisition_environment.py
    │   ├── batch_selector.py
    │   ├── classifier_updater.py
    │   ├── diversity_metrics.py
    │   ├── extract_features.py
    │   └── ...
    │
    ├── rl/
    │   ├── rl_agent.py
    │   ├── rl_policy.py
    │   └── train_rl_agent.py
    │
    └── training/
        ├── evaluate_cnn.py
        ├── train_custom_cnn.py
        └── train_resnet.py
```

Additional test scripts are maintained in the `ral/` and `rl/` directories.

## Technology Stack

- **Programming Language:** Python
- **Deep Learning:** PyTorch, Torchvision
- **Machine Learning:** Scikit-learn
- **Data Processing:** NumPy, Pandas, SciPy
- **Image Processing:** tifffile
- **Visualization:** Matplotlib
- **Reinforcement Learning:** PPO-style Actor-Critic implementation

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/akashrkadam/SAR-Reinforced-Active-Learning.git

cd SAR-Reinforced-Active-Learning
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

For GPU acceleration, install a compatible PyTorch and Torchvision build based on your CUDA environment.

Refer to the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Running the Project

The repository is organized into independent modules.

### Model Training

Custom CNN:

```bash
python -m src.training.train_custom_cnn
```

ResNet-18:

```bash
python -m src.training.train_resnet
```

### Reinforcement Learning

The demonstration PPO implementation is available through:

```bash
python -m src.rl.train_rl_agent
```

### Active Learning

The RAL components are located in:

```text
ral/
```

They include acquisition environment management, state construction, diversity calculations, batch selection, and classifier-update utilities.

**Note:** These scripts may require locally configured datasets, feature artifacts, and experiment inputs. Review their configuration and expected input paths before execution. The commands above identify module entry points; they have not been independently verified against your local dataset configuration.

## Testing

Run the available RAL tests:

```bash
python -m pytest ral/
```

Run the RL tests:

```bash
python -m pytest rl/
```

Some tests may require local data or generated feature artifacts.

## Dataset and Experimental Artifacts

This repository intentionally excludes:

- Original datasets and private data manifests
- Trained model weights and checkpoints
- Generated predictions and experiment outputs
- Intermediate feature artifacts
- Internal research documents

Users must independently obtain datasets they are authorized to use and configure the relevant paths and metadata.

## Limitations

- This is an experimental demonstration codebase.
- The included PPO-style agent is not the actual trained policy used in the separate DRDO–CAIR research project.
- No pretrained model weights or trained policy checkpoints are distributed.
- No benchmark performance metrics are claimed.
- Experimental results depend on dataset configuration, preprocessing, random seeds, dependencies, and hardware.

## Responsible Use

Use only datasets and source code that you are authorized to access and redistribute.

Do not upload confidential research materials, restricted datasets, institutional documents, private model checkpoints, credentials, or unpublished results.

Refer to [`PUBLICATION_SCOPE.md`](PUBLICATION_SCOPE.md) for additional publication details.

## Acknowledgements

Dataset and research references should be added here after their publication details and redistribution permissions have been verified.