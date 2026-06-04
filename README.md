# Fluctuations

Simulation code and numerical outputs accompanying the manuscript
*Quantifying Uncertainty in Wide Two-layer Neural Networks: On the Law of the
Limiting Fluctuation Process*.

This repository is intended for readers who want to reproduce or inspect the
numerical experiment illustrating the PDE-based computation of limiting
predictive variance for wide two-layer neural networks trained by stochastic
gradient descent.

## Repository Structure

- `code/`: scripts for the Monte Carlo benchmark, PDE estimates, and plots.
- `out/`: numerical outputs used to generate the included figure.

## Requirements

The code requires Python 3.10 (or later), with standard scientific libraries:

- `numpy`
- `matplotlib`

## Code

- `code/nn.py`: simulates one large neural-network training trajectory used as a proxy
  for the mean-field trajectory $\bar\mu$, and saves subsampled snapshots.
- `code/pde.py`: computes PDE-based variance estimates from the saved proxy trajectory.
- `code/checkpointing.py`: atomic checkpoint save/delete utilities used
  by long PDE runs to resume safely after interruptions.
- `code/mc.py`: computes the direct Monte Carlo (or *deep ensemble*) reference  
  estimator.
- `code/plots.py`: aggregates the saved outputs and generates the main comparison
  figure `out/variance.png`.
- `code/*.sh`: shell scripts used to launch batches of computations.

## Outputs

- `mc.npz`: Monte Carlo reference output.
- `pde*.npz`: PDE-based variance estimates; in `pde{r}.npz`, the index `r`
  identifies the proxy trajectory run used to approximate $\bar\mu$.
- `variance.png`: comparison between PDE-based estimates and the Monte Carlo
  curve.

*Remark:* Intermediate proxy neural-network trajectory files such as `w*.npy`,
`b*.npy`, and `nn*.npz` are not included in the repository, but can be quickly
regenerated with `code/nn.py`.

## Quick Start

From the repository root:

```bash
python3 code/mc.py --outdir out
python3 code/nn.py --run 1 --outdir out
python3 code/pde.py --run 1
python3 code/plots.py --outdir out --outfile variance.png
```

*Remark:* The saved outputs in `out/` are included so that the comparison figure can be inspected without rerunning the full experiment.

## Reference

If you use this code, please cite the accompanying paper:

> Arnaud Descours, Arnaud Guillin, Geoffrey Lacour, Manon Michel, Boris
> Nectoux, and Paul Stos. *Quantifying uncertainty in wide two-layer neural
> networks: on the law of the limiting fluctuation process*.

## License

This repository is distributed under the MIT License. See `LICENSE`.

## Feedback

Bug reports, corrections, and suggestions for improvements are very welcome.
