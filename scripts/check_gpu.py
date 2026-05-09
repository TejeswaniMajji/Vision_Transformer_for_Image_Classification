"""Print PyTorch / CUDA status so you can confirm the NVIDIA GPU is visible."""

from __future__ import annotations

import sys


def main() -> int:
    import torch

    cuda = torch.cuda.is_available()
    print(f"Python: {sys.version.split()[0]}")
    print(f"torch: {torch.__version__}")
    print(f"torch.cuda.is_available(): {cuda}")
    if cuda:
        print(f"cuda version (build): {torch.version.cuda}")
        print(f"device count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  [{i}] {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(0)
        print(f"  memory total: {props.total_memory / 1024**3:.2f} GiB")
    else:
        print("No CUDA device visible to PyTorch.")
        print("If you have an NVIDIA GPU, install CUDA-enabled PyTorch — see docs/gpu_setup_windows.md")
    return 0 if cuda else 1


if __name__ == "__main__":
    raise SystemExit(main())
