# NVIDIA GPU on Windows (ASUS ROG / GTX 1650, etc.)

Training uses the Hugging Face `Trainer`, which runs on **CUDA** automatically when `torch.cuda.is_available()` is true. If you installed PyTorch with **pip** using only the default index, you often get a **CPU-only** build; then training is very slow and you may see warnings about `pin_memory` with no accelerator.

## 1. Driver

Install or update the **NVIDIA Game Ready / Studio driver** from [NVIDIA drivers](https://www.nvidia.com/Download/index.aspx). Reboot if prompted.

## 2. CUDA-enabled PyTorch (recommended)

If you already installed **CPU** PyTorch via `pip install -r requirements.txt`, remove it first so CUDA wheels are not mixed:

```powershell
py -m pip uninstall -y torch torchvision
```

In your activated virtual environment, from the project root:

```powershell
py -m pip install --upgrade pip
py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
py -m pip install -r requirements-core.txt
```

`cu124` matches current PyTorch CUDA 12.4 wheels and works with recent drivers on consumer GPUs (including GTX 1650).

**Do not** run `pip install -r requirements.txt` after this if your goal is GPU — that file pulls CPU `torch`/`torchvision` from PyPI and can **replace** your CUDA build. Use `requirements-core.txt` after installing CUDA PyTorch, or use `.\run.ps1 setup-gpu`.

## 3. Verify

```powershell
$env:PYTHONPATH = (Get-Location).Path
py scripts/check_gpu.py
```

You should see `torch.cuda.is_available(): True` and your GPU name (e.g. NVIDIA GeForce GTX 1650).

## 4. Train

```powershell
$env:PYTHONPATH = (Get-Location).Path
py scripts/train.py --config configs/train.yaml --model-config configs/model.yaml
```

The first training steps should be **much faster** than on CPU (seconds per step instead of tens of seconds), and the `pin_memory` warning without an accelerator should disappear.

## Optional: mixed precision

On GTX 1650 (Turing), you can try `use_fp16: true` in `configs/train.yaml` for extra speed and lower VRAM use, after you confirm CUDA training is stable.

## Troubleshooting

| Symptom | What to try |
|--------|-------------|
| `torch.cuda.is_available()` is False | Reinstall torch with the `--index-url` line above; confirm one venv only. |
| Out of memory | Lower `per_device_train_batch_size` in `configs/train.yaml` or set `use_fp16: true`. |
| DLL / CUDA errors | Update GPU driver; ensure you did not mix CPU and CUDA torch in the same venv. |
