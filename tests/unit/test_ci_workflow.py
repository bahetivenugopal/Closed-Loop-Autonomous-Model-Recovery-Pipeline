"""
Unit tests for the CI/CD workflow (.github/workflows/ci-cd.yml).

Verifies:
1. The workflow file is valid YAML.
2. Lint, type check, unit and integration test steps.
3. Model validation (feature schema, reference baseline integrity).
4. Immutable image tags and the Trivy scan.
5. Staging probes (/health, /ready, /predict) and the tear-down after every run.
"""

from pathlib import Path
import pytest
import yaml


@pytest.mark.unit
class TestCIWorkflow:
    """Test suite for CI/CD Pipeline."""

    def test_workflow_file_exists_and_parses_yaml(self):
        """Verify .github/workflows/ci-cd.yml is valid YAML."""
        workflow_path = Path(".github/workflows/ci-cd.yml")
        assert workflow_path.exists(), "ci-cd.yml does not exist"

        content = workflow_path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(content)

        assert "name" in parsed
        assert "jobs" in parsed

    def test_workflow_contains_required_pipeline_stages(self):
        """Verify presence of key pipeline jobs and verification steps."""
        workflow_path = Path(".github/workflows/ci-cd.yml")
        content = workflow_path.read_text(encoding="utf-8")

        # 1. Quality & Tests
        assert "mypy" in content
        assert "flake8" in content
        assert "pytest tests/unit/" in content
        assert "pytest tests/integration/" in content

        # 2. Model Validation & Schema Check
        assert "FEATURE_COLUMNS" in content
        assert "verify_reference_integrity" in content

        # 3. Docker & Immutable Tagging
        assert "github.sha" in content
        assert "trivy" in content.lower()

        # 4. Staging Deployment, Probes & Smoke Test
        assert "/health" in content
        assert "/ready" in content
        assert "/predict" in content

        # 5. Staging is torn down after every run, also after a failure
        assert "if: always()" in content
        assert "docker compose down" in content
