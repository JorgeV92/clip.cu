from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_required_codex_files_exist() -> None:
    required = [
        "AGENTS.md",
        "CODEX_TASK.md",
        "START_CODEX.md",
        "docs/STATUS.md",
        "docs/ARCHITECTURE.md",
        "docs/REVIEW_CHECKLIST.md",
        "clip.cu",
    ]
    missing = [path for path in required if not (ROOT / path).is_file()]
    assert not missing, f"missing required files: {missing}"


def test_required_repository_directories_exist() -> None:
    required = [
        "benchmarks",
        "cuda",
        "dev/cuda",
        "docs",
        "include/clipcu",
        "python",
        "scripts",
        "src",
        "tests",
    ]
    missing = [path for path in required if not (ROOT / path).is_dir()]
    assert not missing, f"missing required directories: {missing}"


def test_status_declares_an_active_stage_awaiting_human_review() -> None:
    text = (ROOT / "docs/STATUS.md").read_text()
    assert "## Active stage" in text
    assert "State: **ACTIVE**" in text
    assert "Human approval: **PENDING**" in text
