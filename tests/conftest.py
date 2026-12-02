"""
共通 fixture。実音楽ライブラリ・実 HOME・外部ネットワークを使わない。
"""
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


class NetworkBlocked(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """HOME・バックアップ先・設定ファイルを一時ディレクトリへ隔離し、オフラインにする"""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MIR_TAGGER_OFFLINE", "1")
    monkeypatch.setenv("MIR_TAGGER_BACKUP_DIR", str(tmp_path / "backups"))
    monkeypatch.delenv("MIR_TAGGER_CONFIG", raising=False)
    monkeypatch.delenv("MIR_TAGGER_ESSENTIA_MODELS_DIR", raising=False)


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    """外部通信・外部コマンド起動を試みたら試験を失敗させる"""
    def _blocked(*args, **kwargs):
        raise NetworkBlocked("network/subprocess access is blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
    monkeypatch.setattr(os, "system", _blocked)


def _sine(seconds: float = 2.0, sr: int = 44100) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32")


@pytest.fixture
def music_dir(tmp_path) -> Path:
    d = tmp_path / "music"
    d.mkdir()
    return d


@pytest.fixture
def make_audio(music_dir):
    """合成音源を music_dir に作る。fmt: mp3 / flac / m4a / wav"""
    sf = pytest.importorskip("soundfile")

    def _make(fmt: str, name: str = "track") -> Path:
        out = music_dir / f"{name}.{fmt}"
        audio = _sine()
        if fmt == "wav":
            sf.write(out, audio, 44100)
        elif fmt == "flac":
            sf.write(out, audio, 44100, format="FLAC")
        elif fmt == "mp3":
            lameenc = pytest.importorskip("lameenc")
            enc = lameenc.Encoder()
            enc.set_bit_rate(128)
            enc.set_in_sample_rate(44100)
            enc.set_channels(1)
            enc.set_quality(7)
            pcm = (audio * 32767).astype("int16").tobytes()
            out.write_bytes(enc.encode(pcm) + enc.flush())
        elif fmt == "m4a":
            afconvert = "/usr/bin/afconvert"
            if not Path(afconvert).exists():
                pytest.skip("afconvert not available")
            wav = music_dir / f"{name}_src.wav"
            sf.write(wav, audio, 44100)
            subprocess.run([afconvert, "-f", "m4af", "-d", "aac", str(wav), str(out)],
                           check=True, capture_output=True)
            wav.unlink()
        else:
            raise ValueError(fmt)
        return out

    return _make
