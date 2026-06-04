#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nn.py

Simulates one SGD training trajectory of a one-hidden-layer neural network 
and saves subsampled snapshots to disk.

Toy dataset:
- Data points (x, y) are drawn i.i.d. from π:
  x ~ Uniform([-1, 1]),
  y = x**3 + ε, ε ~ N(0, 0.05**2).

Neural network:
- f(x) = (1/N) * sum_i tanh(w_i * x + b_i), 
  with input x in R, and parameter vector (w, b) in (R^2)^N.

Training:
  Runs SGD for `iterations = N * T` steps with mini-batch size B 
  and fixed learning rate alpha (effective step size gamma = alpha / N). 
  The full trajectory is not stored; instead, we save 
  `K = iterations // stride` snapshots evenly spaced in time.

Outputs:
- out/w{run}.npy : float32 memmap array of shape (K, N).
- out/b{run}.npy : float32 memmap array of shape (K, N).
- out/nn{run}.npz: metadata (N, T, B, alpha, iterations, stride, K, etc.).

Typical usage:
  python3 nn.py --run 1

Notes:
- Reproducibility: RNG seed = run, unless overridden.
- Memory: snapshots are written via NumPy memmaps to avoid RAM blow-up.
"""

import argparse
from pathlib import Path
import numpy as np
import numpy.random as rnd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Simulate one NN training trajectory and save snapshots.")
    p.add_argument("--run", type=int, required=True, help="Trajectory seed index.")
    p.add_argument("--N", type=int, default=10000, help="Number of neurons.")
    p.add_argument("--stride", type=int, default=6, help="Snapshot stride (in SGD iterations).")

    # Hyperparameters
    p.add_argument("--T", type=float, default=10.0, help="Training time (iterations = int(N*T)).")
    p.add_argument("--B", type=int, default=20, help="Mini-batch size.")
    p.add_argument("--alpha", type=float, default=600.0, help="Learning rate.")

    # IO
    p.add_argument("--outdir", type=str, default="out", help="Output directory.")
    p.add_argument("--seed", type=int, default=None, help="Optional explicit RNG seed.")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    run = int(args.run)
    if run <= 0:
        raise ValueError("--run must be a positive integer (1,2,3,...)")

    N = int(args.N)
    stride = int(args.stride)
    if N <= 0 or stride <= 0:
        raise ValueError("--N and --stride must be positive integers")

    T = float(args.T)
    B = int(args.B)
    alpha = float(args.alpha)

    gamma = alpha / N  
    iterations = int(N * T)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # RNG
    seed = int(args.seed) if args.seed is not None else int(run)
    rng = rnd.default_rng(seed)

    # Snapshot schedule
    K = iterations // stride
    if K <= 0:
        raise ValueError("--stride too large")

    # Checkpoints at midpoints of each stride block
    snapshots = (np.arange(K, dtype=np.int64) * stride) + (stride // 2)

    # Allocate on disk (float32 to reduce IO)
    w_path = outdir / f"w{run}.npy"
    b_path = outdir / f"b{run}.npy"
    weights = np.lib.format.open_memmap(w_path, mode="w+", dtype=np.float32, shape=(K, N))
    biases = np.lib.format.open_memmap(b_path, mode="w+", dtype=np.float32, shape=(K, N))

    print(f"[NN] run={run} seed={seed} N={N} stride={stride} K={K} iterations={iterations}")

    # Initialization
    w = rng.standard_normal(N, dtype=np.float64) / 10.0
    b = rng.standard_normal(N, dtype=np.float64) / 10.0

    # Training loop
    i = 0
    next = int(snapshots[i])

    # For speed: preallocate some arrays where possible (B is small, but helps clarity)
    for k in range(iterations):
        # Mini-batch (x, y) ~ π
        x = 2.0 * rng.random(B, dtype=np.float64) - 1.0
        y = x**3 + rng.standard_normal(B, dtype=np.float64) * 0.05

        # Forward pass
        a = np.tanh(np.outer(x, w) + b)                           # (B, N)

        # Gradients
        residuals = y - a.mean(axis=1)                            # (B,)
        da = 1.0 - a * a                                          # (B, N)
        dw = (residuals[:, None] * x[:, None] * da).mean(axis=0)  # (N,)
        db = (residuals[:, None] * da).mean(axis=0)               # (N,)

        # SGD step
        w += gamma * dw
        b += gamma * db

        # Save snapshot
        j = k + 1
        if i < K and j == next:
            weights[i] = w.astype(np.float32, copy=False)
            biases[i] = b.astype(np.float32, copy=False)
            i += 1
            if i < K:
                next = int(snapshots[i])

    # Flush memmaps
    weights.flush()
    biases.flush()

    # Save metadata
    meta = dict(
        run=run,
        seed=seed,
        N=N,
        T=T,
        B=B,
        alpha=alpha,
        gamma=float(gamma),
        iterations=iterations,
        stride=stride,
        K=int(K),
        snapshots=snapshots,
    )

    nn_path = outdir / f"nn{run}.npz"
    np.savez(nn_path, **meta)
    print(f"     saved: {w_path}")
    print(f"     saved: {b_path}")
    print(f"     saved: {nn_path}")


if __name__ == "__main__":
    main()
