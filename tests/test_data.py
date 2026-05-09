from src.config import load_app_config


def test_load_app_config_has_expected_defaults() -> None:
    cfg = load_app_config("configs/train.yaml")
    assert cfg.data.dataset_name == "cifar100"
    assert cfg.training.num_train_epochs >= 1
    assert cfg.runtime.num_labels == 100
