# Data Artifacts

This folder stores data-level metadata generated from training pipelines.

- `metadata.json` - split sizes, class distribution, `id2label`, and config snapshot

Do not commit large raw datasets here. This project uses Hugging Face datasets to fetch CIFAR-100.
