"""設定値の解決（環境変数 > 設定ファイル > 既定）"""
from pathlib import Path

import pytest

from src.config import Config


def test_models_dir_default_expands_home(tmp_path):
    assert Config.essentia_models_dir() == tmp_path / "home" / "essentia_models"


def test_models_dir_config_file(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"essentia_models_dir: {tmp_path / 'from_file'}\n")
    monkeypatch.setenv("MIR_TAGGER_CONFIG", str(cfg))
    assert Config.essentia_models_dir() == tmp_path / "from_file"


def test_models_dir_env_beats_file(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"essentia_models_dir: {tmp_path / 'from_file'}\n")
    monkeypatch.setenv("MIR_TAGGER_CONFIG", str(cfg))
    monkeypatch.setenv("MIR_TAGGER_ESSENTIA_MODELS_DIR", str(tmp_path / "from_env"))
    assert Config.essentia_models_dir() == tmp_path / "from_env"


def test_backup_dir_and_offline(tmp_path, monkeypatch):
    assert Config.backup_dir() == tmp_path / "backups"
    assert Config.offline() is True
    monkeypatch.delenv("MIR_TAGGER_BACKUP_DIR")
    monkeypatch.delenv("MIR_TAGGER_OFFLINE")
    assert Config.backup_dir() == tmp_path / "home" / ".mir-tagger" / "backups"
    assert Config.offline() is False


def test_broken_config_file_is_ignored(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(": : [")
    monkeypatch.setenv("MIR_TAGGER_CONFIG", str(cfg))
    assert Config.essentia_models_dir() == tmp_path / "home" / "essentia_models"


def test_analyzers_follow_config(tmp_path, monkeypatch):
    pytest.importorskip("essentia")
    from src.analyzers.mood_analyzer import MoodAnalyzer
    from src.analyzers.genre_analyzer import GenreAnalyzer

    monkeypatch.setenv("MIR_TAGGER_ESSENTIA_MODELS_DIR", str(tmp_path / "m"))
    assert MoodAnalyzer().models_dir == tmp_path / "m"
    assert GenreAnalyzer(use_panns=False).musicnn_model_path == str(tmp_path / "m" / "msd-musicnn-1.pb")
    assert MoodAnalyzer(models_dir=str(tmp_path / "x")).models_dir == tmp_path / "x"


def test_network_is_blocked():
    import urllib.request
    with pytest.raises(Exception) as e:
        urllib.request.urlopen("http://example.com", timeout=1)
    assert "blocked" in str(e.value)
