param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("setup", "setup-gpu", "train", "train-baseline", "evaluate", "report", "api", "api8001", "ui", "test", "lint", "docker", "check-gpu")]
    [string]$Task
)

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $env:PYTHONPATH) {
    $env:PYTHONPATH = $ProjectRoot
} elseif ($env:PYTHONPATH -notlike "*$ProjectRoot*") {
    $env:PYTHONPATH = "$ProjectRoot;$env:PYTHONPATH"
}

switch ($Task) {
    "setup" {
        py -m pip install --upgrade pip
        py -m pip install -r requirements.txt
    }
    "setup-gpu" {
        py -m pip install --upgrade pip
        py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
        py -m pip install -r requirements-core.txt
    }
    "train" {
        py scripts/train.py --config configs/train.yaml --model-config configs/model.yaml
    }
    "train-baseline" {
        py scripts/train_baseline.py --config configs/train.yaml --model-config configs/model.yaml
    }
    "evaluate" {
        py scripts/evaluate.py --config configs/train.yaml --model-config configs/model.yaml
    }
    "report" {
        py scripts/update_results.py
    }
    "api" {
        Remove-Item Env:SKIP_HUB_FALLBACK -ErrorAction SilentlyContinue
        py -m uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
    }
    "api8001" {
        Remove-Item Env:SKIP_HUB_FALLBACK -ErrorAction SilentlyContinue
        py -m uvicorn src.serving.api:app --host 127.0.0.1 --port 8001
    }
    "ui" {
        py -m streamlit run app/ui.py
    }
    "test" {
        py -m pytest -q
    }
    "lint" {
        py -m ruff check src scripts tests app
    }
    "docker" {
        docker compose up --build
    }
    "check-gpu" {
        py scripts/check_gpu.py
    }
}
