# Architecture Overview

## High-Level Components

1. **Data Layer**
   - Loads CIFAR-100 from Hugging Face datasets.
   - Builds train/validation/test splits and stores metadata.
   - Applies training/evaluation transforms aligned with ViT preprocessor stats.

2. **Training Layer**
   - Config-driven training entrypoint (`scripts/train.py`).
   - Hugging Face `Trainer` with early stopping, checkpointing, and metric computation.
   - MLflow logs run parameters and metrics.

3. **Evaluation Layer**
   - Dedicated evaluation command (`scripts/evaluate.py`).
   - Produces top-1/top-5, micro/macro F1, classification report, and confusion matrix.
   - Generates failure-case artifacts for model debugging.

4. **Serving Layer**
   - FastAPI service for health, metadata, and prediction endpoints.
   - Streamlit UI that consumes API for interactive demos.

5. **MLOps Layer**
   - Unit/integration tests in `tests/`.
   - GitHub Actions CI for lint + tests.
   - Dockerfiles and `docker-compose.yml` for local deployment.

## Data Flow

```mermaid
flowchart LR
raw[CIFAR100Dataset] --> split[SplitAndTransforms]
split --> train[TrainerWithMLflow]
train --> model[SavedModelArtifacts]
model --> eval[EvaluateAndErrorAnalysis]
model --> api[FastAPIService]
api --> ui[StreamlitUI]
```

## Why This Design Works for Interviews

- Shows both **scientific rigor** (evaluation/error analysis) and **engineering maturity** (API/CI/Docker).
- Separates concerns into modular files, making extension easier.
- Enables reproducibility through config-first training and scripted runs.
