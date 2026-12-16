from pathlib import Path

from blameworthy.benchmark import data_root


def test_data_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("BLAMEWORTHY_DATA", str(tmp_path))
    assert data_root() == tmp_path


def test_data_root_source_checkout(monkeypatch):
    monkeypatch.delenv("BLAMEWORTHY_DATA", raising=False)
    assert data_root() == Path(__file__).resolve().parents[1] / "data"
