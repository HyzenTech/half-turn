"""v1.1 pipeline config: its own database, the longer window and the frozen reading moment."""
from halfturn import v11
from halfturn.utils import load_config


def test_v11_config_changes_only_what_it_should():
    base, cfg = load_config(), v11.config()
    assert cfg["paths"]["duckdb"] != base["paths"]["duckdb"]           # v1.0 tables (check 3) never touched
    assert cfg["window_s"] == {"before": 1.5, "after": 1.0}
    assert base["window_s"]["after"] == 0.5
    assert cfg["orient"]["read_delay_s"] == cfg["contact"]["delay_s"] == 0.32
    assert base["orient"]["read_delay_s"] == 0.0
    assert cfg["review3"] == base["review3"] and cfg["receptions"] == base["receptions"]
