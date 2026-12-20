"""
Checks the GitHub test workflow installs the pinned packages and runs the whole test folder.
"""

from pathlib import Path

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "tests.yml"


def test_workflow_installs_the_pinned_packages():
    assert "pip install -r requirements.txt" in WORKFLOW.read_text()


def test_workflow_runs_the_whole_test_folder():
    assert "python -m pytest tests/" in WORKFLOW.read_text()
