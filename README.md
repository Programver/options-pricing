# Quantitative Options Pricing Engine

A hybrid **Python + C++** derivatives pricing pipeline. Python pulls a live options chain and calibrates the Heston stochastic volatility model to it; a C++ engine then prices the contract under four independent numerical methods and computes the full risk profile. A **Streamlit web app** puts the whole pipeline behind an interactive dashboard.

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py        # compiles the C++ engine on first launch
```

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
└────────────┬─────────────┘                            │  • Heston 2D FDM         │
             │                                          │  • Greeks (FD bumping)   │
             │        ┌───────────────────────┐         └────────────▲─────────────┘
             └───────►│  Streamlit front end  │── pricer --json ─────┘
                      │  streamlit_app.py     │   (all inputs as CLI flags,
                      └───────────────────────┘    JSON results back)
```

The Streamlit app calls the same calibration code in-process and drives the C++ binary through `engine.py`, passing every input on the command line (`pricer --json ...`) so concurrent users never share the parameter file.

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
Central finite-difference bumping around the FDM solver (the nine solves run concurrently). The spot bump is never smaller than one grid cell: the price is bilinearly interpolated, so a bump inside a single cell sees a straight line and Gamma would collapse to zero.

| Greek | Bump | Formula |
|-------|------|---------|
| Delta | ±max(1% of S₀, one grid cell) | `(V₊ − V₋) / 2ΔS` |
| Gamma | ±max(1% of S₀, one grid cell) | `(V₊ − 2V₀ + V₋) / ΔS²` |
| Vega  | ±0.01 on v₀ | `(V₊ − V₋) / 2Δv` — sensitivity to *initial variance*, not constant vol |
| Theta | −1 day on T | `(V_tomorrow − V_today) / Δt` |
| Rho   | ±100 bps on r | `(V₊ − V₋) / 2Δr` |

---

## Repository Layout

| File | Role |
|------|------|
| `streamlit_app.py` | Web dashboard — calibration, pricing, Greeks, smiles and price profiles |
| `engine.py` | Python bridge to the C++ engine: compiles on demand, runs `pricer --json`, parses results |
| `app.py` | Terminal orchestrator — prompts for a ticker, runs calibration, invokes the C++ binary |
| `calibrate_heston.py` | Characteristic-function Heston pricer, BSM helpers + SLSQP calibration to live market data |
| `heston_params.txt` | Handoff file: κ, θ, σ, ρ, v₀, S₀, r (one per line) |
| `main.cpp` | C++ driver — loads parameters (file and/or CLI flags), prices across all models, prints the dashboard or JSON |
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
pip install -r requirements.txt
```

**Launch the web app**

```bash
streamlit run streamlit_app.py
```

The app compiles the C++ engine automatically the first time (a C++11 compiler such as `g++` must be on the `PATH`). In the sidebar:

1. **Market model** — either calibrate to a live ticker (pick expiries, strike window, risk-free rate, optional Feller constraint) or type the Heston parameters in by hand.
2. **Contract** — call/put, strike and days to expiry.
3. **Engine settings** — Monte Carlo paths/steps, binomial steps, FDM grid, Greeks on/off.

Tabs show the model comparison (with the Monte Carlo confidence interval and the exact European Heston price as a benchmark), Heston vs BSM Greeks, the calibrated implied-volatility smiles per expiry, value-vs-spot and model-smile curves, and the methodology. Results, calibration data and a ready-made `heston_params.txt` can be downloaded.

**Deploy**

* *Streamlit Community Cloud* — point it at `streamlit_app.py`; `requirements.txt` and `packages.txt` (which installs `g++`) are picked up automatically.
* *Docker* — `docker build -t options-pricing . && docker run -p 8501:8501 options-pricing`

**Compile the C++ engine manually** (for the terminal pipeline)

```bash
g++ -std=c++11 -O2 -pthread main.cpp PayOff.cpp BlackScholes.cpp BinomialTree.cpp \
    HestonMonteCarlo.cpp HestonFDM.cpp Greeks.cpp -o pricer
```

> `-O2` is not optional in practice — the Greeks routine runs the FDM solver nine times (concurrently) over a 100 × 50 × 5,000 grid.

**Run the terminal pipeline**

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

The engine also accepts every input as a flag and can emit JSON:

```bash
./pricer --json --type call --strike 400 --days 60 --mc-paths 250000 --ns 200 --nv 100
```

Flags not given fall back to `heston_params.txt` (model) and the defaults above (contract and grid). Available flags: `--type`, `--strike`, `--days`/`--T`, `--S0`, `--r`, `--kappa`, `--theta`, `--sigma`, `--rho`, `--v0`, `--params`, `--mc-paths`, `--mc-steps`, `--tree-steps`, `--ns`, `--nv`, `--nt`, `--smax-mult`, `--vmax`, `--no-greeks`.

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

- **Feller condition.** `2κθ ≥ σ²` can be imposed as a smooth SLSQP inequality constraint (`enforce_feller=True`, a checkbox in the app). It is off by default: equity smiles usually need more vol-of-vol than Feller allows, and forcing it pushes θ and σ to their bounds.
- **Multi-expiry calibration.** By default the calibrator fits the expiries nearest to 1, 2, 3 and 6 months (at least 14 days out) simultaneously. One smile fixes v₀, ρ and σ; the term structure is what separates κ from θ.
- **Explicit scheme stability.** The FDM solver is explicit, so it is only conditionally stable. The engine raises `Nt` automatically to the stability bound for the chosen grid and maturity, so long-dated contracts no longer diverge.
- **Risk-free rate.** Defaults to the live 13-week T-bill yield (`^IRX`), falling back to 4% when unavailable.
- **Monte Carlo is European.** The MC routine evaluates the payoff only at terminal spot; the FDM solver is the one that handles early exercise.
- **FDM boundary conditions.** At `v = 0` the solver integrates the degenerate PDE `∂U/∂t + rS·∂U/∂S + κθ·∂U/∂v − rU = 0` with a one-sided difference in `v`; at `S_max` it extrapolates linearly and at `v_max` it uses Neumann. The spot grid is the main source of remaining error: compare a 100 × 50 and a 200 × 100 grid before relying on a price.
- **No dividends** are modelled.

---

## Author

**Natabar Pradhan** — April 2, 2026

See [`Options Pricing Engine.pdf`](Options%20Pricing%20Engine.pdf) for the full theoretical treatment.
