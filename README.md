# Quantitative Options Pricing Engine

A hybrid **Python + C++** derivatives pricing pipeline. Python pulls a live options chain and calibrates the Heston stochastic volatility model to it; a C++ engine then prices the contract under four independent numerical methods and computes the full risk profile.

The accompanying whitepaper — [`Options Pricing Engine.pdf`](Options%20Pricing%20Engine.pdf) — documents the underlying theory and derivations.

---

## Architecture

The two halves are deliberately separated by responsibility, and communicate through a flat parameter file:

```
┌──────────────────────────┐     heston_params.txt      ┌──────────────────────────┐
│  Python  —  Calibration  │ ─────────────────────────► │  C++  —  Numerical Core  │
│                          │   κ θ σ ρ v₀ S₀ r          │                          │
│  • yfinance options chain│                            │  • Black-Scholes-Merton  │
│  • Semi-analytical Heston│                            │  • CRR Binomial Tree     │
│  • SLSQP least-squares   │                            │  • Heston Monte Carlo    │
└──────────────────────────┘                            │  • Heston 2D FDM         │
                                                        │  • Greeks (FD bumping)   │
                                                        └──────────────────────────┘
```

Python is used where flexibility matters (data wrangling, optimization). C++ is used where it counts — the FDM solver alone sweeps a 100 × 50 grid across 5,000 time steps, and the Greeks routine re-runs that solver nine times.

---

## Models Implemented

### Black-Scholes-Merton
Closed-form European call/put pricing, with the standard normal CDF expressed through `std::erf`. Serves as the analytical baseline against which the stochastic-volatility results are read.

### Cox-Ross-Rubinstein Binomial Tree
Standard CRR lattice with `u = e^(σ√Δt)`, `d = 1/u`, and risk-neutral probability `p = (e^(rΔt) − d)/(u − d)`. Two variants ship:

- `SimpleBinomialTree` — backward induction, European exercise.
- `AmericanBinomialTree` — adds the early-exercise check `max(hold, intrinsic)` at every node.

### Heston Monte Carlo
Euler-Maruyama discretization of the Heston SDE pair:

```
dSₜ = r·Sₜ·dt + √vₜ·Sₜ·dW¹ₜ
dvₜ = κ(θ − vₜ)·dt + σ·√vₜ·dW²ₜ        ⟨dW¹, dW²⟩ = ρ·dt
```

Correlated shocks are produced by Cholesky decomposition (`Z_v = ρZ₁ + √(1−ρ²)·Z₂`). The stock leg is integrated in log-space for stability, and the variance leg uses a **full-truncation** scheme (`v⁺ = max(v, 0)`) so the CIR process can never take the square root of a negative variance. Default: 100,000 paths × 30 steps, Mersenne Twister RNG.

### Heston Finite Difference Method (2D Explicit)
Direct solution of the Heston PDE on an `(S, v, t)` grid:

```
∂U/∂t + ½vS²·∂²U/∂S² + ρσvS·∂²U/∂S∂v + ½σ²v·∂²U/∂v² + rS·∂U/∂S + κ(θ−v)·∂U/∂v − rU = 0
```

All derivatives are central differences; the cross-term `∂²U/∂S∂v` uses the four-corner stencil. The grid sweeps backward from the terminal payoff, applying `max(continuation, intrinsic)` at every node — which is what makes this the **American** pricer in the suite. The final price is recovered by bilinear interpolation across the four grid nodes bracketing the true `(S₀, v₀)`.

### The Greeks
Central finite-difference bumping around the FDM solver:

| Greek | Bump | Formula |
|-------|------|---------|
| Delta | ±1% of S₀ | `(V₊ − V₋) / 2ΔS` |
| Gamma | ±1% of S₀ | `(V₊ − 2V₀ + V₋) / ΔS²` |
| Vega  | ±0.01 on v₀ | `(V₊ − V₋) / 2Δv` — sensitivity to *initial variance*, not constant vol |
| Theta | −1 day on T | `(V_tomorrow − V_today) / Δt` |
| Rho   | ±100 bps on r | `(V₊ − V₋) / 2Δr` |

---

## Repository Layout

| File | Role |
|------|------|
| `app.py` | Orchestrator — prompts for a ticker, runs calibration, invokes the C++ binary |
| `calibrate_heston.py` | Characteristic-function Heston pricer + SLSQP calibration to live market data |
| `heston_params.txt` | Handoff file: κ, θ, σ, ρ, v₀, S₀, r (one per line) |
| `main.cpp` | C++ driver — loads parameters, prices across all models, prints the dashboard |
| `PayOff.{h,cpp}` | Abstract payoff functor; `PayOffCall` / `PayOffPut` derivations |
| `BlackScholes.{h,cpp}` | Analytical BSM pricing and the normal CDF |
| `BinomialTree.{h,cpp}` | CRR lattice, European and American |
| `HestonMonteCarlo.{h,cpp}` | Path simulation under stochastic volatility |
| `HestonFDM.{h,cpp}` | 2D explicit PDE solver with early exercise |
| `Greeks.{h,cpp}` | Risk metrics via finite-difference bumping |

The payoff hierarchy is what keeps the pricers generic: every model takes a `const PayOff&` and calls `thePayOff(S)`, so adding an exotic payoff requires no change to any pricing routine.

---

## Quick Start

**Clone**

```bash
git clone https://github.com/Programver/options-pricing.git
cd options-pricing
```

**Install Python dependencies**

```bash
pip install numpy scipy pandas yfinance
```

**Compile the C++ engine**

```bash
g++ -std=c++11 -O2 main.cpp PayOff.cpp BlackScholes.cpp BinomialTree.cpp \
    HestonMonteCarlo.cpp HestonFDM.cpp Greeks.cpp -o pricer
```

> `-O2` is not optional in practice — the Greeks routine runs the FDM solver nine times over a 100 × 50 × 5,000 grid.

**Run the pipeline**

```bash
python app.py
```

Enter a liquid ticker when prompted (`AAPL`, `SPY`, `TSLA`, `NVDA`). The pipeline then:

1. Pulls the live options chain via `yfinance`
2. Filters to traded contracts within ±10% of spot
3. Calibrates κ, θ, σ, ρ, v₀ by minimizing squared pricing error (SLSQP)
4. Hands the calibrated parameters to the C++ engine
5. Prices a 30-day at-the-money **American put** across all four models
6. Reports the Greeks

The two stages also run independently:

```bash
python calibrate_heston.py AAPL   # writes heston_params.txt
./pricer                          # reads it
```

---

## Sample Output

```
--- Heston Parameters Loaded ---
Spot Price : $398.73
Risk-Free  : 4%

=========================================
         PRICING ENGINE DASHBOARD
=========================================
1. Black-Scholes (Analytical)  : $...
2. Binomial Tree (1000 Steps)  : $...
3. Heston Monte Carlo (100k)   : $...
4. Heston FDM (American PDE)   : $...
=========================================

--- OPTION RISK PROFILE ---
Delta : ...  (Directional Risk)
Gamma : ...  (Convexity Risk)
Vega  : ...  (Volatility Risk)
Theta : ...  (Time Decay per year)
Rho   : ...  (Interest Rate Risk)
```

Reading the dashboard: BSM and the binomial tree are fed `σ = √v₀`, so they price under *constant* volatility and act as reference points. The two Heston figures should diverge from them in the direction implied by the calibrated `ρ` — that spread is the volatility smile the model is capturing. The FDM number carries an additional early-exercise premium the other three do not.

---

## Numerical Notes and Caveats

- **Feller condition.** The calibrator returns a penalty of `1e6` whenever `2κθ ≤ σ²`, steering the optimizer toward parameter sets where variance stays strictly positive.
- **Explicit scheme stability.** The FDM solver is explicit, so it is only conditionally stable — `Nt = 5000` is chosen to satisfy that condition on the default grid. Coarsening the time axis without also coarsening `Ns`/`Nv` will diverge.
- **Risk-free rate is hardcoded** at 4% in `calibrate_heston.py`. Swap in a live Treasury yield for production use.
- **Expiration selection.** Calibration targets `expirations[2]` (the third listed expiry) as a heuristic for adequate liquidity, rather than the front-month.
- **Monte Carlo is European.** The MC routine evaluates the payoff only at terminal spot; the FDM solver is the one that handles early exercise.
- **FDM boundary conditions** are deliberately simple (linear extrapolation at `S_max`, Neumann at `v_max`). They are adequate given `S_max = 2·S₀`, but are the first thing to refine for deep-in-the-money contracts.

---

## Author

**Natabar Pradhan** — April 2, 2026

See [`Options Pricing Engine.pdf`](Options%20Pricing%20Engine.pdf) for the full theoretical treatment.
