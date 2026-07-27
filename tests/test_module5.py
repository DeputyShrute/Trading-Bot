import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.report_generator import ReportGenerator


@pytest.fixture
def temp_workspace():
    """Create a temporary directory structure for tests and clean up after."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="test_mod5_"))
    data_dir = tmp_dir / "data"
    log_dir = tmp_dir / "logs"
    models_dir = tmp_dir / "models"

    data_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    yield {
        "root": tmp_dir,
        "data_dir": data_dir,
        "log_dir": log_dir,
        "models_dir": models_dir,
    }

    shutil.rmtree(tmp_dir, ignore_errors=True)


def test_report_generator_initialization(temp_workspace):
    """Test ReportGenerator directory initialization."""
    generator = ReportGenerator(
        data_dir=temp_workspace["data_dir"],
        log_dir=temp_workspace["log_dir"],
        models_dir=temp_workspace["models_dir"],
    )

    assert generator.data_dir == temp_workspace["data_dir"]
    assert generator.log_dir == temp_workspace["log_dir"]
    assert generator.models_dir == temp_workspace["models_dir"]


def test_report_generator_execution(temp_workspace):
    """Test end-to-end Markdown daily report generation."""
    generator = ReportGenerator(
        data_dir=temp_workspace["data_dir"],
        log_dir=temp_workspace["log_dir"],
        models_dir=temp_workspace["models_dir"],
    )

    target_md = temp_workspace["data_dir"] / "test_report.md"
    result_path = generator.generate_report(
        symbol="EURUSD=X",
        force_refresh=False,
        output_file=target_md,
    )

    assert result_path.exists()
    assert result_path == target_md

    with open(result_path, "r", encoding="utf-8") as fh:
        content = fh.read()

    # Verify key sections exist in the Markdown content
    assert "# 📈 Daily Signal & ML Inference Report" in content
    assert "## 🎯 Executive Summary" in content
    assert "## 📊 Market State & Key Indicators" in content
    assert "## 🕯️ Candlestick Pattern Triggers" in content
    assert "## 🤖 Model Inference & Signal Rules" in content
    assert "EURUSD=X" in content


def test_dashboard_import():
    """Verify that dashboard.app imports successfully without syntax errors."""
    import dashboard.app as app

    assert app is not None
