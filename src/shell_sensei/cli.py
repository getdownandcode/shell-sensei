"""CLI entry point for shell-sensei."""

from __future__ import annotations

import typer

from shell_sensei import __version__

app = typer.Typer(
    name="shell-sensei",
    help="Turn plain-English questions into safe, reviewed shell commands.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"shell-sensei {__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the application version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """Root CLI callback."""


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
