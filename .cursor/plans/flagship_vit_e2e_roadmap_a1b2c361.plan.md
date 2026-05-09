---
name: Flagship ViT E2E Roadmap
overview: Transform the current notebook-only ViT prototype into a flagship, production-grade CIFAR-100 project with reproducible training, robust evaluation, experiment tracking, CI/CD, FastAPI serving, and Streamlit/Gradio UI for data scientist + ML engineer portfolio impact.
todos:
  - id: phase1-foundation
    content: Create project skeleton, configs, dependency management, and reproducible setup
    status: completed
  - id: phase2-data
    content: Implement CIFAR-100 data ingestion, transforms, validation, and metadata artifacts
    status: completed
  - id: phase3-train-track
    content: Implement configurable ViT training pipeline with MLflow tracking and checkpointing
    status: completed
  - id: phase4-eval
    content: Add robust evaluation, baseline model, and error analysis reporting
    status: completed
  - id: phase5-serve
    content: Build FastAPI inference service and Streamlit/Gradio UI consuming API
    status: completed
  - id: phase6-ops
    content: Add tests, CI workflow, Dockerfiles, and compose orchestration
    status: completed
  - id: phase7-portfolio
    content: Polish README, architecture docs, model card, and interview-ready narrative
    status: completed
isProject: false
---

# Flagship End-to-End ViT Plan (CIFAR-100)

## Outcome Target
Build a hiring-grade project that demonstrates full ML lifecycle:
- Problem framing and data versioning
- Reproducible training + experiment tracking
- Rigorous evaluation + error analysis
- Production-style serving (API + UI)
- Containerization, CI, tests, and clean docs

## Current Baseline (What exists now)
- Notebook prototype: [e:\Tejeswani\Vision_Transformer_for_Image_Classification\vit.ipynb](e:\Tejeswani\Vision_Transformer_for_Image_Classification\vit.ipynb)
- Saved model metadata: [e:\Tejeswani\Vision_Transformer_for_Image_Classification\trained_model\config.json](e:\Tejeswani\Vision_Transformer_for_Image_Classification\trained_model\config.json) and [e:\Tejeswani\Vision_Transformer_for_Image_Classification\trained_model\preprocessor_config.json](e:\Tejeswani\Vision_Transformer_for_Image_Classification\trained_model\preprocessor_config.json)

## Target Architecture
```mermaid
flowchart LR
user[User] --> ui[StreamlitOrGradioUI]
user --> api[FastAPIInferenceService]
ui --> api
api --> registry[ModelRegistryArtifacts]

subgraph trainstack [TrainingAndExperimentStack]
raw[CIFAR100RawData] --> prep[DataPrepAndValidation]
prep --> train[TrainPipeline]
train --> eval[EvaluationAndErrorAnalysis]
eval --> registry
train --> track[MLflowTracking]
end

subgraph ops [MLOps]
ci[CIPipeline] --> tests[TestSuite]
ci --> docker[DockerBuild]
docker --> deploy[DeployableImages]
end
```

## Phase 1 - Project Foundation and Reproducibility
Create a production-ready repository skeleton and configuration-first workflow.

### Planned additions
- `src/` package structure for data, training, evaluation, inference
- central config via YAML/JSON + dataclass/pydantic loader
- deterministic seeding and unified path management
- environment/dependency management

### Files to create/update
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\README.md](e:\Tejeswani\Vision_Transformer_for_Image_Classification\README.md)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\requirements.txt](e:\Tejeswani\Vision_Transformer_for_Image_Classification\requirements.txt) (or `pyproject.toml`)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\config.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\config.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\configs\train.yaml](e:\Tejeswani\Vision_Transformer_for_Image_Classification\configs\train.yaml)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\.gitignore](e:\Tejeswani\Vision_Transformer_for_Image_Classification\.gitignore)

## Phase 2 - Data Pipeline (CIFAR-100)
Replace notebook-only loading with reusable, testable data module.

### Planned additions
- CIFAR-100 ingestion, split strategy, transforms, dataloaders
- dataset validation checks (shape, class distribution, corruption checks)
- artifactized data metadata (class map, split stats)

### Files to create/update
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\data\dataset.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\data\dataset.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\data\transforms.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\data\transforms.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\data\validate.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\data\validate.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\artifacts\data\README.md](e:\Tejeswani\Vision_Transformer_for_Image_Classification\artifacts\data\README.md)

## Phase 3 - Training Pipeline + Experiment Tracking
Productionize ViT training with clean entrypoints and tracking.

### Planned additions
- training script (`python -m ...`) with configurable hyperparameters
- MLflow tracking (params, metrics, artifacts, model version)
- checkpointing, early stopping, best-model selection
- optional mixed precision and gradient accumulation for efficiency

### Files to create/update
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\models\vit_model.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\models\vit_model.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\train\trainer.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\train\trainer.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\train\metrics.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\train\metrics.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\scripts\train.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\scripts\train.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\configs\model.yaml](e:\Tejeswani\Vision_Transformer_for_Image_Classification\configs\model.yaml)

## Phase 4 - Evaluation, Baselines, and Error Analysis
Demonstrate scientist-level rigor and clear storytelling.

### Planned additions
- strong metrics: top-1/top-5, macro/micro F1, per-class precision/recall
- confusion matrix and failure-case visual analysis
- benchmark baseline (e.g., small CNN or ResNet18) for comparison
- final report artifacts and reproducible evaluation command

### Files to create/update
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\eval\evaluate.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\eval\evaluate.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\eval\error_analysis.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\eval\error_analysis.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\scripts\evaluate.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\scripts\evaluate.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\reports\results.md](e:\Tejeswani\Vision_Transformer_for_Image_Classification\reports\results.md)

## Phase 5 - Inference Serving (API + UI)
Show end-user productization skills.

### Planned additions
- FastAPI service with `/health`, `/predict`, `/metadata`
- request/response schemas and model loading abstraction
- Streamlit/Gradio UI consuming the API
- batch inference utility and latency logging

### Files to create/update
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\serving\api.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\serving\api.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\serving\schemas.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\serving\schemas.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\serving\predictor.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\src\serving\predictor.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\app\ui.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\app\ui.py)

## Phase 6 - Testing, CI/CD, and Containerization
Turn the project into a reliable engineering artifact.

### Planned additions
- unit tests for data, metrics, and inference pipeline
- API integration tests
- GitHub Actions CI: lint, tests, smoke inference
- Dockerfiles for API/UI + docker-compose for local run

### Files to create/update
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\tests\test_data.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\tests\test_data.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\tests\test_metrics.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\tests\test_metrics.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\tests\test_api.py](e:\Tejeswani\Vision_Transformer_for_Image_Classification\tests\test_api.py)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\.github\workflows\ci.yml](e:\Tejeswani\Vision_Transformer_for_Image_Classification\.github\workflows\ci.yml)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\Dockerfile.api](e:\Tejeswani\Vision_Transformer_for_Image_Classification\Dockerfile.api)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\Dockerfile.ui](e:\Tejeswani\Vision_Transformer_for_Image_Classification\Dockerfile.ui)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\docker-compose.yml](e:\Tejeswani\Vision_Transformer_for_Image_Classification\docker-compose.yml)

## Phase 7 - Portfolio Packaging for Placements
Maximize recruiter and interviewer impact.

### Planned additions
- polished README with architecture diagram, metrics snapshots, demo GIF
- Model card and limitations/ethics section
- STAR-style interview talking points (problem, decisions, trade-offs)
- concise “How to run in 5 minutes” section

### Files to create/update
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\README.md](e:\Tejeswani\Vision_Transformer_for_Image_Classification\README.md)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\docs\architecture.md](e:\Tejeswani\Vision_Transformer_for_Image_Classification\docs\architecture.md)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\docs\model_card.md](e:\Tejeswani\Vision_Transformer_for_Image_Classification\docs\model_card.md)
- [e:\Tejeswani\Vision_Transformer_for_Image_Classification\docs\interview_notes.md](e:\Tejeswani\Vision_Transformer_for_Image_Classification\docs\interview_notes.md)

## Execution Strategy
- Implement phase-by-phase with runnable checkpoints.
- Keep notebook only as demo/analysis artifact; core logic moves to `src/`.
- After each phase: run tests, update docs, and create one clean commit.

## Definition of Done (Flagship Level)
- One-command training and evaluation from configs.
- Experiments tracked and comparable.
- API + UI both running locally via Docker.
- CI passing on every push.
- README + docs strong enough for recruiter/interviewer walkthrough in under 10 minutes.