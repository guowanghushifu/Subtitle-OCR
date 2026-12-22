"""Check the release notes generator against real tags in an isolated repository."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "release_notes.py"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.check_output(["git", *args], encoding="utf-8").strip()

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.org")
    git("config", "commit.gpgSign", "false")
    git("config", "tag.gpgSign", "false")
    git("commit", "--allow-empty", "-m", "feat: 初始功能")
    git("tag", "-a", "v1.0.0", "-m", "First release")
    return git


def render(tag, *args):
    return subprocess.check_output(
        [sys.executable, SCRIPT, tag, "--repo", "owner/project", *args], encoding="utf-8"
    )


def test_change_categories_and_range(repo):
    for subject in (
        "fix(ocr): 修复字幕丢失", "feat(ui)!: 新增界面", "perf: 减少内存占用",
        "refactor(core): 简化解码", "其他事项", "docs(ui): 跳过文档",
        "test: 跳过测试", "ci: 跳过构建", "chore(release): 跳过版本号",
    ):
        repo("commit", "--allow-empty", "-m", subject)
    repo("tag", "v1.1.0-beta.1")
    body = render("v1.1.0-beta.1")
    assert "跳过" not in body and "初始功能" not in body
    assert "新增功能\n\n- 新增界面" in body and "问题修复\n\n- 修复字幕丢失" in body
    assert "性能优化\n\n- 减少内存占用" in body and "功能优化\n\n- 简化解码" in body
    assert "其他变更\n\n- 其他事项" in body
    assert "/commit/" + repo("rev-parse", "HEAD~4") in body
    assert "/compare/v1.0.0...v1.1.0-beta.1" in body


def test_first_release_and_retry_with_windows(repo, tmp_path):
    mac = "SubtitleOCR-v1.0.0-macOS-arm64.dmg"
    win = "SubtitleOCR-v1.0.0-Windows-x64.exe"
    initial = render("v1.0.0", "--assets", "release-assets/" + mac, mac + ".sha256")
    assert "初始功能" in initial and "/commits/v1.0.0" in initial
    assert mac in initial and win not in initial and ".sha256" not in initial
    path = tmp_path / "existing.json"
    body = f"前言\n\n{initial}\n\n补充说明"
    path.write_text(json.dumps({"body": body, "assets": [{"name": mac}]}), encoding="utf-8")
    updated = render("v1.0.0", "--existing", path, "--assets", win)
    assert updated.startswith("前言") and updated.endswith("补充说明")
    assert updated.count("初始功能") == 1
    assert f"/download/v1.0.0/{mac}" in updated and f"/download/v1.0.0/{win}" in updated
    path.write_text(json.dumps({"body": "完全手写的说明"}), encoding="utf-8")
    assert render("v1.0.0", "--existing", path) == ""


def test_maintenance_only_release(repo):
    repo("commit", "--allow-empty", "-m", "ci: 调整构建环境")
    repo("tag", "v1.0.1")
    body = render("v1.0.1")
    assert "调整构建环境" not in body and "完整变更记录" in body
    assert "/compare/v1.0.0...v1.0.1" in body
