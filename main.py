#!/usr/bin/env python3
"""AutoInfer entry point — delegates entirely to the Click CLI."""
from autoinfer.cli.commands import cli

if __name__ == "__main__":
    cli()
