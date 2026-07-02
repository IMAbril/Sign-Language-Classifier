"""Tests for the label mapping and path configuration."""
from src import config


def test_labels_has_24_classes():
    assert len(config.LABELS) == 24


def test_labels_exclude_j_and_z():
    # 'J' (9) and 'Z' (25) require motion and must not be present.
    assert 9 not in config.LABELS
    assert 25 not in config.LABELS
    assert "J" not in config.LABELS.values()
    assert "Z" not in config.LABELS.values()


def test_label_mapping_is_consistent():
    assert config.LABELS[0] == "A"
    assert config.LABELS[8] == "I"
    assert config.LABELS[10] == "K"
    assert config.LABELS[24] == "Y"
    for idx, letter in config.LABELS.items():
        assert config.LETTER_TO_INDEX[letter] == idx


def test_model_path_points_inside_project():
    assert config.MODEL_FINAL_PATH.endswith("final_mlp_n35.bin")
    assert str(config.PROJECT_ROOT) in config.MODEL_FINAL_PATH


def test_pixel_geometry():
    assert config.IMG_SIZE == 28
    assert config.N_PIXELS == 784
