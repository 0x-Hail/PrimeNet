###### PrimeNet
A neural network trained to be faster than the reinmann formula while getting a really high accuracy,the ideas are mine the code is ai generated.


# Spectral PrimeNet: Neural Surrogate for Riemann's Explicit Formula

A PyTorch research experiment exploring whether a neural network can learn the prime-counting function $\pi(x)$ from Riemann zeta zero frequencies—and benchmarking its speed and extrapolation accuracy against Riemann's analytical explicit formula.

## Key Results (Unseen Validation Range: $1.6\text{M} \le x \le 2.0\text{M}$)

Across 1,000 unseen test points where $\pi(x) \approx 135,000$, our scale-invariant **Spectral PrimeNet** achieves **99.997% accuracy** while running **15x to 60x faster** than evaluating Riemann's explicit formula directly:

| Model / Method | Avg Error (Primes Off) | Relative Accuracy | Inference Time (1,000 pts) | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline MLP** ($\text{Li}(x)$ + 10 Zeros) | 23.20 primes | 99.983% | 0.842 ms | — |
| **Residual MLP** ($R(x)$ + 10 Zeros) | 13.49 primes | 99.990% | 0.857 ms | — |
| **Amplitude-Scaled MLP** ($\sqrt{x}/\ln(x)$ + 25 Zeros) | 11.40 primes | 99.992% | 1.145 ms | — |
| **Spectral PrimeNet (500 Zeros)** | **4.03 primes** | **99.997%** | **1.166 ms** | **15.3x faster** |
| **Riemann $R(x)$ Formula (500 Zeros)** | **3.70 primes** | **99.997%** | 17.792 ms | 1.0x |
| **Spectral PrimeNet (2,000 Zeros)** | **6.24 primes** | **99.995%** | **1.393 ms** | **60.7x faster** |
| **Riemann $R(x)$ Formula (2,000 Zeros)** | **2.20 primes** | **99.998%** | 84.555 ms | 1.0x |

## Core Engineering Breakthroughs

1. **Eliminating Timestamp Overfitting (Scale Invariance):**
   Feeding monotonic features like $x$ or $\ln(x)$ allows standard MLPs to memorize training coordinates and fail outside the training window. Removing monotonic inputs and normalizing the residual target by the theoretical wave envelope $\frac{\sqrt{x}}{\ln(x)}$ forces the network to learn pure periodic phase interference:
   $$y(x) = \frac{\pi(x) - R(x)}{\sqrt{x} / \ln(x)}$$
2. **Spectral Linear Skip Architecture:**
   Combining a direct linear wave-superposition layer over $[\sin(\gamma_k \ln x), \cos(\gamma_k \ln x)]$ with a heavily regularized non-linear residual branch enables the network to rediscover Riemann's Fourier coefficients from data without distorting wave harmonics.
3. **Instant-Rollback + Adaptive LR Training Loop:**
   To prevent noisy mini-batch gradients from knocking weights off narrow minima, validation loss is checked every epoch—any worsening step immediately rolls back to the best saved checkpoint and halves the learning rate upon plateauing, stopping cleanly after 20 stagnant epochs.
4. **Disk-Backed Memory Mapping (`np.memmap`):**
   Precomputes multi-thousand zeta zero wave matrices directly onto SSD-paged memory maps, keeping GPU VRAM under **500 MB** and host RAM under **1.5 GB**.

## Why Neural Networks Approximate $\pi(x)$ Instead of Proving the Riemann Hypothesis
* **Empirical vs. Deductive:** A neural network verifies statistical patterns over finite training data ($x \le 2\text{M}$), whereas the Riemann Hypothesis requires a deductive proof for all infinitely many non-trivial zeros.
* **Macroscopic Density vs. Discrete Primes:** With finite zeta frequencies, waves form a smooth curve within $\pm 4$ primes. Pinpointing single primes ($+1$ step jumps) requires infinite harmonics or deterministic divisibility tests (e.g., Miller-Rabin).

## Repository Structure
* `export_chart_and_formula.py` — Loads trained weights, plots the prime staircase comparison chart, and extracts the learned algebraic wave formula.
* `prime_staircase_comparison.png` — Visual comparison of true $\pi(x)$, Spectral PrimeNet, and Riemann's explicit formula.
