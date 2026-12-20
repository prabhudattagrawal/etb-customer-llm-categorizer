"""Run folders for the multi-model flow in ETB_LLM_Categoriser.ipynb (v1.5.0).

Resolves per-model settings, moves an earlier run out of the way before training,
estimates training time, and keeps ``reports/run_info.json``, the record that
ETB_Model_Comparison.ipynb reads. Nothing here trains or loads a model.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SMOKE_SUFFIX = "_smoke"
BACKUP_FOLDER = "_backups"
OVERRIDES = ("iters", "batch", "grad_accum", "rank", "alpha", "learning_rate", "num_layers", "max_seq")


def resolve_run(name, spec, shared, smoke=False, smoke_iters=30):
    """One MODEL_RUNS entry with the shared settings filled in.

    Keys in ``OVERRIDES`` that the entry sets win over ``shared``. A smoke run trains for
    ``smoke_iters`` steps and writes to ``<run folder>_smoke``.
    """
    run = {"label": name, "train": True, "evaluate": True, **spec}
    for key in OVERRIDES:
        if run.get(key) is None:
            run[key] = shared[key]
    output_dir = Path(run["output_dir"])
    if smoke:
        run["iters"] = smoke_iters
        output_dir = output_dir.with_name(output_dir.name + SMOKE_SUFFIX)
    run.update(output_dir=output_dir, key=output_dir.name, smoke=smoke)
    return run


def estimated_hours(run, seconds_per_validation=35, eval_every=100):
    """Training hours including validation. Step time was taken at batch 2 and scales with batch."""
    share = run["seconds_per_step"] / 3.15         # validation was estimated for the 3.15 s/step model
    validations = run["iters"] // eval_every + 1
    return (run["iters"] * run["seconds_per_step"] * run["batch"] / 2
            + validations * seconds_per_validation * share) / 3600


def has_files(folder):
    folder = Path(folder)
    return folder.is_dir() and any(path.is_file() for path in folder.rglob("*"))


def backup_run(run_dir, now=None):
    """Move a run folder to ``_backups/<run_key>_<YYYYmmdd_HHMMSS>/`` beside it.

    Returns the new path, or None when the folder is missing or holds no files.
    """
    run_dir = Path(run_dir)
    if not has_files(run_dir):
        return None
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    target = run_dir.parent / BACKUP_FOLDER / f"{run_dir.name}_{stamp}"
    if target.exists():                            # shutil.move would nest the run inside it
        raise FileExistsError(f"Backup folder already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(run_dir), str(target))
    return target


def backup_reports(run_dir, now=None):
    """Copy ``reports/`` to ``_backups`` before an evaluation-only job overwrites it."""
    run_dir = Path(run_dir)
    if not has_files(run_dir / "reports"):
        return None
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    target = run_dir.parent / BACKUP_FOLDER / f"{run_dir.name}_reports_{stamp}"
    shutil.copytree(run_dir / "reports", target / "reports")
    return target


def peak_memory_gb(log_path):
    """Largest 'Peak mem 5.1 GB' in a training log; None when mlx-lm did not print it."""
    log_path = Path(log_path)
    if not log_path.is_file():
        return None
    found = re.findall(r"Peak mem(?:ory)?:?\s*([0-9.]+)\s*GB", log_path.read_text(errors="replace"), re.I)
    return max(map(float, found)) if found else None


def training_info(run):
    """The run_info.json fields that describe how a run is trained."""
    return {
        "model": run["label"], "model_id": run["model_id"], "run_key": run["key"],
        "iters": run["iters"], "batch": run["batch"], "grad_accum": run["grad_accum"],
        "rank": run["rank"], "alpha": run["alpha"], "learning_rate": run["learning_rate"],
        "num_layers": run["num_layers"], "max_seq": run["max_seq"], "smoke": run["smoke"],
        "train_seconds": None, "eval_seconds": None, "peak_memory_gb": None,
    }


def read_info(run_dir):
    path = Path(run_dir) / "reports" / "run_info.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def sampling_note(info):
    """How to read the scores, given how the evaluation rows were drawn; "" when not recorded."""
    floor = info.get("eval_min_per_class")
    if floor is None:
        return ""
    if floor > 0:
        return "Small categories are over-sampled, so accuracy is not a population estimate."
    return ("The rows are a plain random sample, so accuracy estimates the score on the whole test split; "
            "small categories have few rows and noisy scores.")


def update_info(run_dir, **fields):
    """Merge fields into run_info.json, so a failed evaluation keeps the training record."""
    path = Path(run_dir) / "reports" / "run_info.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    info = {**read_info(run_dir), **fields}
    path.write_text(json.dumps(info, indent=2) + "\n")
    return info


def execute_notebook(source, executed, env=None, cwd=None, cell_timeout=2400):
    """Run ``source`` in its own kernel and save the executed copy; ``source`` is not changed.

    Never raises. Returns "ok", or "FAILED: ..." with the end of the error. The copy is also
    saved when cells fail: the remaining cells still run and the copy shows the errors.
    """
    source, executed = Path(source), Path(executed)
    try:
        import nbformat
        from jupyter_client.kernelspec import KernelSpecManager

        # Use the kernel whose Python is running this one, so it sees the same packages.
        kernel = next((name for name, spec in KernelSpecManager().get_all_specs().items()
                       if spec["spec"]["argv"][0] == sys.executable), None)
        executed.parent.mkdir(parents=True, exist_ok=True)
        executed.unlink(missing_ok=True)           # an old copy must not pass for this run
        completed = subprocess.run(
            [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--allow-errors",
             "--output", executed.name, "--output-dir", str(executed.parent),
             f"--ExecutePreprocessor.timeout={cell_timeout}",      # seconds per cell
             *([f"--ExecutePreprocessor.kernel_name={kernel}"] if kernel else []), str(source)],
            cwd=cwd or source.parent, env={**os.environ, **(env or {})}, capture_output=True, text=True)
        if completed.returncode or not executed.is_file():
            tail = " | ".join((completed.stdout + completed.stderr).strip().splitlines()[-5:])
            return f"FAILED: {source.name} did not finish (exit {completed.returncode}): {tail}"
        errors = [f"{output.ename}: {output.evalue}"
                  for cell in nbformat.read(executed, as_version=4).cells if cell.cell_type == "code"
                  for output in cell.outputs if output.output_type == "error"]
        return f"FAILED: {len(errors)} cell(s): " + "; ".join(errors)[-600:] if errors else "ok"
    except Exception as error:
        return f"FAILED: {type(error).__name__}: {error}"
