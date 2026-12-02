"""CLI（main / batch_analyze / post_process）の書込とバックアップ"""
import hashlib
import sys
from pathlib import Path

import pytest

pytest.importorskip("essentia")

import src.main as main_mod
import batch_analyze
from src import post_process


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def backups(tmp_path) -> list:
    return [p for p in (tmp_path / "backups").rglob("*") if p.is_file() and p.name != "manifest.tsv"]


@pytest.fixture
def fake_analyze(monkeypatch):
    monkeypatch.setattr(
        main_mod, "analyze_file",
        lambda *a, **k: {"tags": "[Key:Am]", "analysis": {}},
    )
    monkeypatch.setattr(batch_analyze, "analyze_file",
                        lambda *a, **k: {"tags": "[Key:Am]", "analysis": {}})


def run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["main", *argv])
    main_mod.main()


@pytest.mark.parametrize("extra,expect_backup", [
    ([], True), (["--backup"], True), (["--no-backup"], False)])
def test_main_write(extra, expect_backup, fake_analyze, make_audio, tmp_path, monkeypatch):
    src = make_audio("flac")
    run_main(monkeypatch, str(src), "-f", "tags", "-w", *extra)
    assert bool(backups(tmp_path)) is expect_backup


def test_main_without_write_does_not_modify(fake_analyze, make_audio, tmp_path, monkeypatch):
    src = make_audio("flac")
    before = sha256(src)
    run_main(monkeypatch, str(src), "-f", "tags")
    assert sha256(src) == before
    assert not backups(tmp_path)


def test_batch_process_file(fake_analyze, make_audio, tmp_path):
    a, b = make_audio("flac", "a"), make_audio("flac", "b")
    assert batch_analyze.process_file(str(a), True, True, "comment")["status"] == "success"
    assert len(backups(tmp_path)) == 1
    assert batch_analyze.process_file(str(b), True, False, "comment")["status"] == "success"
    assert len(backups(tmp_path)) == 1


def test_batch_space_check(make_audio, monkeypatch):
    src = make_audio("flac")
    monkeypatch.setattr(batch_analyze.shutil, "disk_usage",
                        lambda p: type("U", (), {"free": 1})())
    assert batch_analyze.check_backup_space([str(src)]) is False


CLUB_TAGS = "[Genre:house][Dance:High][Energy:High]"


def run_post(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["post_process", *argv])
    post_process.main()


def test_post_process_requires_write(make_audio, music_dir, tmp_path, monkeypatch):
    from src.metadata.tag_writer import TagWriter
    src = make_audio("flac")
    TagWriter(backup=False).write_tags(str(src), CLUB_TAGS, append=False)
    before = sha256(src)
    run_post(monkeypatch, str(src), "--add-club-tag")
    assert sha256(src) == before and not backups(tmp_path)

    run_post(monkeypatch, str(src), "--add-club-tag", "-w")
    assert backups(tmp_path)
    assert sha256(src) != before
