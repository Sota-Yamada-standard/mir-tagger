"""TagWriter の既定バックアップの回帰試験（essentia 不要）"""
import hashlib
import shutil
from pathlib import Path

import pytest
from mutagen import File as MutagenFile

from src.metadata.tag_writer import TagWriter

FORMATS = ["mp3", "flac", "m4a"]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_comment(p: Path) -> str:
    audio = MutagenFile(p)
    if p.suffix == ".mp3":
        return str(audio.tags.getall("COMM")[0])
    if p.suffix == ".flac":
        return audio["comment"][0]
    return audio.tags["©cmt"][0]


@pytest.mark.parametrize("fmt", FORMATS)
def test_default_backs_up_outside_music_dir(fmt, make_audio, tmp_path, music_dir):
    src = make_audio(fmt)
    before = sha256(src)
    result = TagWriter().write_tags(str(src), "[Key:Am]", append=False)

    backup = Path(result["backup_path"])
    assert str(backup).startswith(str(tmp_path / "backups"))
    assert sha256(backup) == before
    assert read_comment(src) == "[Key:Am]"
    # 元ファイルのフォルダにバックアップを作らない
    assert [p.name for p in music_dir.iterdir()] == [src.name]


@pytest.mark.parametrize("fmt", FORMATS)
def test_no_backup_writes_without_backup(fmt, make_audio, tmp_path):
    src = make_audio(fmt)
    result = TagWriter(backup=False).write_tags(str(src), "[Key:C]", append=False)
    assert result["backup_path"] is None
    assert not (tmp_path / "backups").exists()
    assert read_comment(src) == "[Key:C]"


@pytest.mark.parametrize("fmt", FORMATS)
def test_backup_failure_aborts_write(fmt, make_audio, monkeypatch):
    src = make_audio(fmt)
    before = sha256(src)

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copy2", boom)
    with pytest.raises(OSError):
        TagWriter().write_tags(str(src), "[Key:Am]", append=False)
    assert sha256(src) == before


def test_manifest_appended(make_audio, tmp_path):
    src = make_audio("flac")
    original = sha256(src)
    result = TagWriter().write_tags(str(src), "[Key:Am]", append=False)
    manifests = list((tmp_path / "backups").glob("*/manifest.tsv"))
    assert len(manifests) == 1
    rows = manifests[0].read_text().strip().splitlines()
    assert len(rows) == 1
    _time, orig_path, backup_path, orig_sha = rows[0].split("\t")
    assert orig_path == str(src.resolve())
    assert backup_path == result["backup_path"]
    assert orig_sha == original


def test_explicit_backup_dir_overrides_config(make_audio, tmp_path):
    src = make_audio("flac")
    custom = tmp_path / "custom"
    result = TagWriter(backup_dir=str(custom)).write_tags(str(src), "[Key:Am]", append=False)
    assert result["backup_path"].startswith(str(custom))


def test_backup_same_second_does_not_overwrite(tmp_path, monkeypatch):
    """同じ秒・同じファイルで 2 回バックアップしても、先のバックアップを上書きしない"""
    import src.metadata.tag_writer as tw
    from datetime import datetime as real_dt

    class FixedDT(real_dt):
        @classmethod
        def now(cls, tz=None):
            return real_dt(2026, 1, 2, 3, 4, 5)

    monkeypatch.setattr(tw, "datetime", FixedDT)
    src = tmp_path / "music" / "track.bin"
    src.parent.mkdir()
    src.write_bytes(b"first-version")
    w = TagWriter()
    b1 = w._create_backup(src)
    src.write_bytes(b"second-version-longer")
    b2 = w._create_backup(src)
    assert b1 != b2
    assert b1.read_bytes() == b"first-version"
    assert b2.read_bytes() == b"second-version-longer"
