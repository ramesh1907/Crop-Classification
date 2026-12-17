from cropclass.config import load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg.season.start < cfg.season.end
    assert cfg.segmentation.tile_size == 512
    assert set(cfg.features.statistics) <= {"mean", "median"}


def test_dotted_overrides():
    cfg = load_config(overrides={"model.cv_folds": 3, "season.name": "Rabi 2024-25"})
    assert cfg.model.cv_folds == 3
    assert cfg.season_slug == "rabi_2024_25"
