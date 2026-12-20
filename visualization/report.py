"""Build every figure for one run and save it next to the run reports.

    python -m visualization                       # the run the categoriser wrote
    python -m visualization --skip-behaviour      # parameter views only

PNG charts go to the run's own ``reports/figures`` folder; the 3D views are
written as standalone HTML as well.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from visualization import behaviour, plots, runs


def build(run_key=None, out_dir=None, behaviour_samples=10, with_behaviour=True):
    """Render every figure for one run. Returns {name: path} for what was written."""
    run = runs.load_run(run_key)
    out_dir = runs.figure_dir(run) if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}

    history = runs.training_history(run)
    modules = runs.read_adapter(run.adapter, run.format)
    table = runs.module_table(modules, run.scale)
    checkpoints = runs.checkpoint_table(run)

    figures = {
        "1_training_progress": plots.training_progress(history, run.format, run.title),
        "2_adapter_magnitudes": plots.adapter_magnitudes(table, modules, run.title),
        "3_effective_updates": plots.effective_updates(table, run.title),
    }
    evolution, per_layer = plots.checkpoint_evolution(checkpoints, run.title)
    figures["4_checkpoint_evolution"] = evolution

    for name, figure in figures.items():
        path = out_dir / f"{run.key}_{name}.png"
        figure.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        written[name] = path

    views = {"6a_3d_surface": plots.surface_3d(per_layer, run.title)}
    if checkpoints["step"].nunique() >= 4:
        views["6b_checkpoint_pca"] = plots.checkpoint_pca(checkpoints, run.title)
    else:
        print(f"skipping {run.key}_6b_checkpoint_pca: "
              f"{checkpoints['step'].nunique()} checkpoints, need at least 4")
    for name, figure in views.items():
        path = out_dir / f"{run.key}_{name}.html"
        figure.write_html(path, include_plotlyjs="cdn")
        written[name] = path

    if with_behaviour:
        sample = behaviour.compare(run, behaviour_samples)
        chart, metrics = plots.behaviour(sample, run.model)
        path = out_dir / f"{run.key}_5_before_after_behaviour.png"
        chart.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(chart)
        written["5_before_after_behaviour"] = path
        written["metrics"] = out_dir / f"{run.key}_behaviour_metrics.json"
        written["metrics"].write_text(json.dumps(metrics, indent=2))

    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default=runs.default_run(), choices=sorted(runs.available_runs()))
    parser.add_argument("--out-dir", default=None, help="default: the run's reports/figures")
    parser.add_argument("--behaviour-samples", type=int, default=10, help="records per category")
    parser.add_argument("--skip-behaviour", action="store_true", help="skip model generation")
    args = parser.parse_args(argv)

    written = build(args.run, args.out_dir, args.behaviour_samples, not args.skip_behaviour)
    for name, path in written.items():
        print(f"{name:26} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
