# Vision Transformer · CIFAR-100 · End-to-End ML

**GitHub:** [TejeswaniMajji/Vision_Transformer_for_Image_Classification](https://github.com/TejeswaniMajji/Vision_Transformer_for_Image_Classification)

**Training → evaluation → tracking → serving → UI** in one repo: a Vision Transformer (ViT) pipeline on **CIFAR-100**, aimed at **data scientist** and **software engineer** portfolios—reproducible experiments, production-shaped APIs, and a polished inference client.

### Demo (Streamlit + FastAPI)

<table>
  <tr>
    <td align="center" valign="top" width="33%">
      <strong>Empty state and sidebar</strong><br /><br />
      <img src="images/1.png" alt="Streamlit: configuration and upload area" width="280" />
    </td>
    <td align="center" valign="top" width="34%">
      <strong>Upload and preview</strong><br /><br />
      <img src="images/2.png" alt="Streamlit: image preview" width="280" />
    </td>
    <td align="center" valign="top" width="33%">
      <strong>Predictions and Top-K chart</strong><br /><br />
      <img src="images/3.png" alt="Streamlit: metrics and probability bars" width="280" />
    </td>
  </tr>
</table>

<p align="center"><em>Three-panel flow: configure API URL → upload an image → inspect Top-1 / Top-K scores.</em></p>

---

## Why this project (for recruiters)

| Lens | What it demonstrates |
|------|----------------------|
| **Data science** | ViT fine-tuning on CIFAR-100, strong metrics (top-1/top-5, macro/micro F1), per-class analysis, MLflow experiments, config-driven runs |
| **ML / platform** | FastAPI inference service, typed schemas, health checks, Docker-friendly layout, CI + tests |
| **Software engineering** | Clear module boundaries (`src/data`, `models`, `train`, `eval`, `serving`), scripts + PowerShell tasks, Streamlit as a thin API client |

---

## Stack

| Area | Choices |
|------|---------|
| Model | Vision Transformer (ViT); optional ResNet18 baseline |
| Training | PyTorch, YAML configs, reproducible entrypoints |
| Tracking | MLflow |
| Serving | FastAPI, OpenAPI (`/docs`) |
| UI | Streamlit (dark theme via `.streamlit/config.toml`) |
| Quality | `pytest`, `ruff`, CI |

---

## Repository layout

- `configs/` — Training and model configuration  
- `src/data/` — Dataset loading, transforms, validation  
- `src/models/` — ViT and baseline builders  
- `src/train/` — Training orchestration and metrics  
- `src/eval/` — Evaluation and error analysis  
- `src/serving/` — API schemas and inference  
- `scripts/` — CLI for train / evaluate  
- `app/` — Streamlit UI  
- `tests/` — Unit and integration tests  
- `docs/` — Architecture, model card, interview notes  
- `images/` — Screenshots for this README (`1.png`–`3.png`)

---

## Architecture (high level)

```mermaid
flowchart LR
  subgraph train["Experiment"]
    C[CIFAR-100] --> T[Train ViT]
    T --> M[Artifacts / MLflow]
  end
  subgraph serve["Serving"]
    M --> API[FastAPI /predict]
    API --> UI[Streamlit UI]
  end
```

---

## NVIDIA GPU (Windows, e.g. GTX 1650)

Training is **much faster** on CUDA. The default `pip install torch` wheel is often **CPU-only**.

1. Install CUDA-enabled PyTorch and the rest of the stack: `.\run.ps1 setup-gpu`  
2. Confirm the GPU is visible: `.\run.ps1 check-gpu`  
3. Train as below (or `.\run.ps1 train` — `run.ps1` sets `PYTHONPATH` for you).

See [docs/gpu_setup_windows.md](docs/gpu_setup_windows.md) for drivers, troubleshooting, and optional FP16.

---

## Quick start

1. **Install**
   - CPU / default: `py -m pip install -r requirements.txt`  
   - NVIDIA GPU: `.\run.ps1 setup-gpu` (recommended on CUDA-capable machines)

2. **Train**
   - `py scripts/train.py --config configs/train.yaml --model-config configs/model.yaml`  
   - Quick GPU sanity check: use `configs/train_smoke.yaml` instead of `train.yaml`

3. **Baseline (ResNet18)**  
   - `py scripts/train_baseline.py --config configs/train.yaml --model-config configs/model.yaml`

4. **Evaluate**  
   - `py scripts/evaluate.py --config configs/train.yaml --model-config configs/model.yaml`

5. **Refresh results report**  
   - `py scripts/update_results.py`

6. **API**  
   - `.\run.ps1 api` (port **8000**) — if busy, use `.\run.ps1 api8001` (port **8001**)

7. **UI**  
   - `py -m streamlit run app/ui.py`  
   - Default API URL in the sidebar is **http://127.0.0.1:8001** to match `api8001`. Override with `VIT_API_URL` or the sidebar if you use port 8000.  
   - Theme defaults come from `.streamlit/config.toml` when you run from the repository root.

---

## One-command tasks (PowerShell)

| Command | Purpose |
|---------|---------|
| `.\run.ps1 setup` | Environment setup |
| `.\run.ps1 setup-gpu` | PyTorch CUDA + `requirements-core.txt` |
| `.\run.ps1 check-gpu` | Verify `torch.cuda.is_available()` |
| `.\run.ps1 train` | Train ViT |
| `.\run.ps1 train-baseline` | Train ResNet18 |
| `.\run.ps1 evaluate` | Evaluate |
| `.\run.ps1 report` | Regenerate `reports/results.md` |
| `.\run.ps1 api` | API on **8000** |
| `.\run.ps1 api8001` | API on **8001** when **8000** is taken |
| `.\run.ps1 ui` | Streamlit |
| `.\run.ps1 test` | Tests |
| `.\run.ps1 lint` | Ruff |
| `.\run.ps1 docker` | Docker |

---

## Troubleshooting

### Streamlit UI shows 404 on `/predict`

Often **another process is already using port 8000**, so you get a JSON body like `{"detail":"Not Found"}` from a **different** app.

1. Start **this** API from the repo root with your venv active: `.\run.ps1 api8001`, or `.\run.ps1 api` if **8000** is free.  
2. Open **http://127.0.0.1:8001/** — JSON should include `"service": "vit-cifar100-inference"`.  
3. **http://127.0.0.1:8001/docs** should list **POST `/predict`**.  
4. In Streamlit, **API URL** must match that port (default **8001** aligns with `api8001`).

If GET `/` does not show `vit-cifar100-inference`, you are hitting the wrong server — change the port or free **8000** (`netstat -ano | findstr :8000`).

### `model_loaded: false` in `/health`

The API looks for **saved weights** under `MODEL_PATH` (default `artifacts/models/vit-cifar100`) — e.g. `model*.safetensors` or `pytorch_model.bin`, including inside `checkpoint-*` subfolders.

If nothing is there, the server **falls back** to downloading **`HF_FALLBACK_MODEL`** (default `google/vit-base-patch16-224-in21k`) and attaches a **new 100-class head**. Then **`model_loaded`** can be true with `model_source: hub_fallback` (scores are not meaningful until you fine-tune).

CI sets **`SKIP_HUB_FALLBACK=1`** so tests stay offline. To disable fallback locally, set `SKIP_HUB_FALLBACK=1`.

---

## Portfolio notes

- Exploratory work lives in `vit.ipynb`; production logic is in `src/`.  
- Refresh `reports/results.md` after experiments with `.\run.ps1 report`.  
- **Demo assets:** screenshots in [`images/`](images/) — replace or extend them if you refresh the UI.
