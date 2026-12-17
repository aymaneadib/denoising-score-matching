# Understanding mode weights in score-based generative models

What fixes the mode weights of score-based samplers? A quantitative study on Gaussian mixtures with exact scores
(ordinary Langevin dynamics and the probability-flow ODE).

Project for *Probabilistic Graphical Models* (MVA, M2) by ADIB Aymane Chaoui and MEZIANE Taha.

## Summary

Score-based samplers combine a score estimate with a sampling dynamics, and it is hard to tell which of the two causes
a given error. Here the score is exact (Gaussian mixtures), so only the sampler, its initialization and its noise
schedule can bias the recovered mixing proportions. The study covers:

- **Ordinary Langevin dynamics**: with rare transitions between modes, the final mode weights are fixed by the initial
  distribution. A basin-based approximation predicts them, and the notebook tests it against the barrier between modes.
- **Probability-flow ODE (Heun, VE and VP)**: starting from a Gaussian prior instead of the exact terminal marginal
  biases the weights. A quantile-based prediction, built on the monotone 1-D transport map, gives the bias.
- **Ambient dimension**: for fixed parameters, the mode weights do not depend on the dimension. The dimension can
  still matter through the choice of the noise schedule (maximum pairwise distance heuristic).

## Contents

| Path | Role |
|---|---|
| [score_based_sampling.ipynb](score_based_sampling.ipynb) | The report: theory, experiments, figures and discussion. |
| [denoising_score_matching_slides.pdf](denoising_score_matching_slides.pdf) | Presentation slides. |
| [dsm/](dsm/) | Library used by the notebook (see below). |
| [requirements.txt](requirements.txt) | Package versions of the reported run (Python 3.12, CPU only). |

### The `dsm` package

| Module | Content |
|---|---|
| `config.py` | Seeding and threads (`setup`, `gen`, `seed_of`), number of chains per experiment (`RUN_SIZES`). |
| `mixture.py` | `GMM`: exact score, responsibilities and samples of an isotropic Gaussian mixture at any noise level; `make_gmm`. |
| `schedules.py` | VE and VP noise schedules (`Sched`) and the pairwise-distance rule for the top noise level (`sigma_max_rule`). |
| `samplers.py` | Exact score function and the two samplers: plain Langevin and Heun's scheme for the probability-flow ODE (`run_sampler`). |
| `metrics.py` | Mode-weight estimate, standard error and signed bias (`weight_and_se`, `pooled_weight`, `bias_run`, `zscore`). |
| `predictions.py` | Theoretical predictions: separatrix and barrier, critical noise level, Langevin basin prediction (`p1_predictions`), ODE frozen-weight prediction (`frozen_weight`). |
| `analysis.py` | Row selection for the barrier sweep. |
| `plotting.py` | Matplotlib style and the Langevin initialization-shift figure (`fig_b1`), also saved to `figs/`. |

## Reproducing the results

```bash
pip install -r requirements.txt
jupyter lab score_based_sampling.ipynb
```

Run the notebook from the repository root so that `import dsm` works. All random draws use explicit generators, with
seeds derived from the setting (`seed_of`), so a rerun gives the same numbers. The sizes in `RUN_SIZES` (up to 200,000
chains per ODE configuration) make a full run take a while on CPU. Lower them in [dsm/config.py](dsm/config.py) for a
quick check.

## References

1. Vincent (2011). *A Connection Between Score Matching and Denoising Autoencoders.*
2. Song and Ermon (2019). *Generative Modeling by Estimating Gradients of the Data Distribution.*
3. Ho, Jain and Abbeel (2020). *Denoising Diffusion Probabilistic Models.*
4. Song et al. (2021). *Score-Based Generative Modeling through Stochastic Differential Equations.*
5. Wenliang and Kanagawa (2021). *Blindness of Score-Based Methods to Isolated Components and Mixing Proportions.*
6. Song and Ermon (2020). *Improved Techniques for Training Score-Based Generative Models.*

The complete reference list is at the end of the notebook.
