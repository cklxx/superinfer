"""Exercise lab executables from outside the checkout, using their published files."""

from pathlib import Path
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def lab_cli(tmp_path):
    def invoke(command, *arguments):
        return subprocess.run(
            [sys.executable, str(ROOT / "lab" / f"{command}.py"), *map(str, arguments)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
        )

    return invoke


@pytest.fixture
def experiment_run(lab_cli, tmp_path):
    def create(name="s3_serve", **changes):
        output = tmp_path / name
        config = ROOT / "lab" / "configs" / f"{name}.yaml"
        if changes:
            data = yaml.safe_load(config.read_text()) | changes
            config = tmp_path / f"{name}-variant.yaml"
            config.write_text(yaml.safe_dump(data))
        result = lab_cli("run", config, "--dry-run", "--allow-dirty", "--out", output)
        assert result.returncode == 0, result.stdout + result.stderr
        directory = Path(result.stdout.splitlines()[0].split(" -> ", 1)[1])
        return result, directory

    return create
