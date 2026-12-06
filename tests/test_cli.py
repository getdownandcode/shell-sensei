"""Tests for the CLI entry point."""

from typer.testing import CliRunner

from shell_sensei import __version__
from shell_sensei.cli import app

runner = CliRunner()


def test_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert f"shell-sensei {__version__}" in result.stdout


def test_help_flag() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "shell-sensei" in result.stdout
