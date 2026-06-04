#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mc.py

Computes Monte Carlo estimates of the mean and predictive variance of the
trained one-hidden-layer neural network at a fixed set of input points.

Workflow:
- Repeats the SGD training procedure independently `M` times.
- For each run, trains the network from a fresh random initialization on the
  toy dataset with mini-batches sampled i.i.d. from the data distribution.
- Evaluates the trained network on a uniform grid of 200 inputs in [-1, 1].
- Uses Welford's online algorithm to accumulate the sample mean and unbiased
  sample variance across runs without storing every prediction vector.

Toy dataset:
- Data points (x, y) are drawn i.i.d. from π:
  x ~ Uniform([-1, 1]),
  y = x**3 + ε, ε ~ N(0, 0.05**2).

Neural network:
- f(x) = (1/N) * sum_i tanh(w_i * x + b_i),
  with input x in R, and parameter vector (w, b) in (R^2)^N.

Outputs:
- out/mc.npz: metadata (`N`, `T`, `B`, `alpha`, `M`)
  and arrays `mean`, `var` evaluated on the prediction grid.

Typical usage:
  python3 mc.py --N 500

Notes:
- Hyperparameters are parsed from the command line and default to the same
  values used in `nn.py`.
- This script is the direct Monte Carlo reference estimator used to compare
  against the PDE-based variance approximation.
"""

import argparse
import time
from pathlib import Path
import numpy as np
import numpy.random as rnd


def hms(elapsed: float) -> str:
    """Time formatting hh:mm:ss."""
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = int(elapsed % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Monte Carlo mean and variance estimates.")
    parser.add_argument("--N", type=int, default=2000, help="Number of neurons.")

    # Hyperparameters
    parser.add_argument("--T", type=float, default=10.0, help="Training time (iterations = int(N*T)).")
    parser.add_argument("--B", type=int, default=20, help="Mini-batch size.")
    parser.add_argument("--alpha", type=float, default=600.0, help="Learning rate.")
    parser.add_argument("--M", type=int, default=20000, help="Number of independent Monte Carlo runs.")

    # IO
    parser.add_argument("--outdir", type=str, default="out", help="Output directory.")

    return parser.parse_args()


def predictions(
    inputs: np.ndarray,
    N: int,
    iterations: int,
    B: int,
    gamma: float,
) -> np.ndarray:
    """Trained network's predictions on inputs."""
    # Initialization
    w = rnd.randn(N) / 10.0
    b = rnd.randn(N) / 10.0

    # Training loop
    for _ in range(iterations):
        # Mini-batch (x, y) ~ π
        x = 2.0 * rnd.rand(B) - 1.0
        y = x**3 + rnd.randn(B) * 0.05

        # Forward pass
        a = np.tanh(np.outer(x, w) + b)

        # Gradients
        residuals = y - a.mean(axis=1)
        da = 1.0 - a * a
        dw = (residuals[:, None] * x[:, None] * da).mean(axis=0)
        db = (residuals[:, None] * da).mean(axis=0)

        # SGD step
        w += gamma * dw
        b += gamma * db

    return np.tanh(np.outer(inputs, w) + b).mean(axis=1)


def welford(
    mean: np.ndarray,
    m2: np.ndarray,
    x: np.ndarray,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance online updates."""
    delta = x - mean
    mean += delta / (n + 1)
    m2 += delta**2 * n / (n + 1)
    return mean, m2


def main() -> None:
    args = parse_args()

    # Hyperparameters
    N = int(args.N)
    if N <= 0:
        raise ValueError("--N must be a positive integer")

    T = float(args.T)
    B = int(args.B)
    alpha = float(args.alpha)
    M = int(args.M)
    if T <= 0.0 or B <= 0 or M <= 1:
        raise ValueError("--T must be positive, --B must be positive, and --M must be greater than 1")

    gamma = alpha / N        # Effective SGD step size
    iterations = int(N * T)  # Total number of SGD iterations

    # Inputs for prediction
    inputs = np.linspace(-1, 1, 200)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Buffers
    mean = np.zeros_like(inputs, dtype=float)
    m2 = np.zeros_like(inputs, dtype=float)

    # Monte Carlo loop
    start = time.perf_counter()
    check = max(1, M // 100)  # 1 %

    for k in range(M):
        P = predictions(inputs, N, iterations, B, gamma)
        mean, m2 = welford(mean, m2, P, k)

        # Progress
        if k % check == 0:
            elapsed = time.perf_counter() - start
            print(f"{100 * k / M:.0f}%  ({hms(elapsed)})")

    # Variance estimate (unbiased)
    var = m2 / (M - 1)

    # Save
    out = dict(
        N=N,
        T=T,
        B=B,
        alpha=alpha,
        M=M,
        mean=mean,
        var=var,
    )

    mc_path = outdir / "mc.npz"
    np.savez(mc_path, **out)
    print(f"\nSaved to {mc_path}")


if __name__ == "__main__":
    main()
