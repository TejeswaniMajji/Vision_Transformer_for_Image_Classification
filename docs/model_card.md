# Model Card - ViT CIFAR-100 Classifier

## Model Details

- **Architecture**: Vision Transformer (`google/vit-base-patch16-224-in21k`) fine-tuned for CIFAR-100
- **Task**: Multi-class image classification (100 classes)
- **Framework**: PyTorch + Hugging Face Transformers

## Intended Use

- Demonstration of an end-to-end computer vision ML pipeline.
- Educational and portfolio use for ML engineering/data science workflows.

## Out-of-Scope Use

- Safety-critical decisions.
- Production use without robust monitoring and retraining policies.

## Data

- **Dataset**: CIFAR-100
- **Input**: RGB images, resized to 224x224 for ViT
- **Labels**: 100 fine-grained object classes

## Evaluation

Primary metrics:
- Top-1 accuracy
- Top-5 accuracy
- Macro and micro F1
- Per-class precision/recall/F1

Artifacts:
- `reports/metrics.json`
- `reports/classification_report.json`
- `reports/confusion_matrix.png`
- `reports/hard_failures.json`

## Limitations

- CIFAR-100 has small images and may not reflect real-world high-resolution deployment.
- Performance may vary based on augmentation and compute budget.
- Domain shift can degrade accuracy.

## Ethical Considerations

- Model predictions can be confidently wrong; human review is required in real workflows.
- Ensure transparency when showing automated classification outputs to non-technical stakeholders.
