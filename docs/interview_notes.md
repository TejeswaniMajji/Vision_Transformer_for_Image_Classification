# Interview Notes (STAR-Friendly)

## Problem

- I transformed a notebook-only ViT prototype into a production-style ML project.
- Goal: demonstrate end-to-end ownership from data to deployment for CIFAR-100 classification.

## Key Actions

- Re-architected code into modular `src/` packages and config-driven scripts.
- Added reproducible training with deterministic setup and MLflow tracking.
- Implemented robust evaluation (top-1/top-5, macro/micro F1, confusion matrix, failure analysis).
- Built FastAPI inference API and Streamlit UI for product-style demo.
- Added CI tests and Dockerized services for reliable local deployment.

## Trade-offs

- Chose ViT backbone for modern relevance; accepted higher compute than smaller CNNs.
- Kept baseline model hook for comparison while prioritizing main ViT pipeline.
- Kept notebook as analysis artifact but moved core logic to scripts for reproducibility.

## Results You Should Quote

- Best Top-1 / Top-5 / Macro-F1 from `reports/metrics.json`.
- One concrete failure mode from `reports/hard_failures.json`.
- One engineering quality signal: CI + containerized API/UI.

## What I Would Improve Next

- Add model registry stage-gates and monitoring dashboards.
- Add scheduled retraining and drift checks.
- Add cloud deployment (e.g., Azure/GCP/AWS) and cost-performance benchmarks.
