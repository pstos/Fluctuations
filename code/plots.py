#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plots.py

Aggregates PDE-based variance estimates across multiple runs and compares
them against the Monte Carlo reference curve.

Inputs:
- out/pde{run}.npz for runs in the selected range (1..8).
- out/mc.npz: Monte Carlo reference output produced by `mc.py`.

Workflow:
- Loads the PDE outputs and stacks the PDE variance estimates `V`
  across runs.
- Computes the empirical mean and standard deviation across runs.
- Plots PDE mean as scatter points with uncertainty bars
  (`mean +/- 3 * std`).
- Overlays the Monte Carlo variance curve from `mc.py` (dashed).

Outputs:
- out/variance.png.

Typical usage:
  python3 plots.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate PDE runs and compare them to the Monte Carlo curve."
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="out",
        help="Directory containing pde*.npz and mc.npz.",
    )
    parser.add_argument(
        "--outfile",
        type=str,
        default="variance2.png",
        help="Output figure name, relative to outdir unless absolute.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Variance: PDE mean +/- 3 std across 16 NN runs",
        help="Figure title.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Figure save DPI.")
    args, _ = parser.parse_known_args()
    return args


def resolve_outdir(outdir_arg: str) -> Path:
    outdir = Path(outdir_arg).expanduser()
    if outdir.is_absolute():
        return outdir

    cwd_candidate = outdir.resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    project_candidate = (Path(__file__).resolve().parent.parent / outdir).resolve()
    if project_candidate.exists():
        return project_candidate

    return cwd_candidate


def resolve_output_path(outdir: Path, outfile_arg: str) -> Path:
    outfile = Path(outfile_arg).expanduser()
    if outfile.is_absolute():
        return outfile
    return outdir / outfile


def load_pde(outdir: Path) -> tuple[np.ndarray, np.ndarray]:
    inputs_ref: np.ndarray | None = None
    curves: list[np.ndarray] = []

    for run in range(1, 17):
        path = outdir / f"pde{run}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing PDE output: {path}")

        data = np.load(path)
        inputs = data["inputs"].astype(np.float64, copy=False)
        values = data["V"].astype(np.float64, copy=False)

        if inputs_ref is None:
            inputs_ref = inputs
        elif not np.allclose(inputs, inputs_ref):
            raise ValueError(f"Incompatible PDE input grid in {path}")

        curves.append(values)

    if inputs_ref is None:
        raise ValueError("No PDE runs were loaded")

    return inputs_ref, np.stack(curves, axis=0)


def load_mc(mc_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not mc_path.exists():
        raise FileNotFoundError(f"Missing Monte Carlo output: {mc_path}")

    data = np.load(mc_path)
    var = data["var"].astype(np.float64, copy=False)
    inputs = np.linspace(-1.0, 1.0, var.size)
    return inputs, var


def main() -> None:
    args = parse_args()

    outdir = resolve_outdir(args.outdir)
    mc_path = outdir / "mc.npz"
    out_path = resolve_output_path(outdir, args.outfile)

    pde_inputs, pde_values = load_pde(outdir)
    pde_mean = pde_values.mean(axis=0)
    pde_std = (
        np.zeros_like(pde_mean)
        if pde_values.shape[0] == 1
        else pde_values.std(axis=0, ddof=1)
    )

    mc_inputs, mc_var = load_mc(mc_path)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.errorbar(
        pde_inputs,
        pde_mean,
        yerr=3.0 * pde_std,
        fmt="o",
        color="red",
        ecolor="red",
        markerfacecolor="red",
        markeredgecolor="red",
        markersize=4.5,
        elinewidth=1.0,
        capsize=3,
        alpha=0.85,
        label=r"PDE mean $\pm$ 3 std",
    )
    ax.plot(
        mc_inputs,
        2000 * mc_var,
        color="blue",
        linewidth=1.2,
        label="Monte Carlo",
    )

    ax.set_xlabel("Inputs")
    ax.set_ylabel("Variance")
    ax.set_title(args.title)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=args.dpi)
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
