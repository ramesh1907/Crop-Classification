"""Command-line interface.

    cropclass run all                      # full pipeline
    cropclass run delineate predict        # selected steps (cached upstream steps are reused)
    cropclass run training-features --force
    cropclass run all -c configs/my_district.yaml -s season.start=2024-10-01 -s season.end=2025-04-30
    cropclass steps                        # list steps
"""

from __future__ import annotations

import time

import click

from cropclass import __version__


def _parse_overrides(items: tuple[str, ...]) -> dict:
    import yaml

    out = {}
    for item in items:
        key, _, value = item.partition("=")
        out[key.strip()] = yaml.safe_load(value)
    return out


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="cropclass")
def main() -> None:
    """Field-level crop classification for India (object-based, Sentinel-1/2 + XGBoost)."""


@main.command()
def steps() -> None:
    """List pipeline steps in execution order."""
    from cropclass.pipeline import STEPS

    for i, (name, fn) in enumerate(STEPS.items(), 1):
        doc = (fn.__doc__ or "").strip().splitlines()
        click.echo(f"{i:2d}. {name:18s} {doc[0] if doc else ''}")


@main.command()
@click.argument("names", nargs=-1, required=True)
@click.option("-c", "--config", default="configs/default.yaml", show_default=True, help="YAML config file.")
@click.option("-s", "--set", "overrides", multiple=True, help="Override a config value, e.g. -s model.cv_folds=10")
@click.option("--force", is_flag=True, help="Recompute the named steps even if cached outputs exist.")
def run(names: tuple[str, ...], config: str, overrides: tuple[str, ...], force: bool) -> None:
    """Run pipeline STEPS (or 'all')."""
    import inspect

    from cropclass.config import load_config
    from cropclass.pipeline import STEPS, run_all
    from cropclass.utils.logging import get_logger

    log = get_logger("cropclass")
    cfg = load_config(config, _parse_overrides(overrides))
    t0 = time.time()
    if names == ("all",):
        run_all(cfg)
    else:
        unknown = [n for n in names if n not in STEPS]
        if unknown:
            raise click.BadParameter(f"unknown step(s) {unknown}; see `cropclass steps`")
        for n in names:
            log.info(f"[bold cyan]>>> step: {n}[/bold cyan]")
            fn = STEPS[n]
            kwargs = {"force": force} if "force" in inspect.signature(fn).parameters else {}
            fn(cfg, **kwargs)
    log.info(f"Done in {time.time() - t0:,.0f} s")


if __name__ == "__main__":
    main()
