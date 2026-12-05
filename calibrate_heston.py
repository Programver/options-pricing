"""
Heston calibration layer.

* Semi-analytical Heston pricer (characteristic function, "little Heston trap"
  form) vectorised over strikes with fixed Gauss-Legendre quadrature, so one
  objective evaluation costs a few hundred microseconds instead of 2*N calls
  to scipy.integrate.quad.
* Black-Scholes helpers (price, Greeks, implied volatility) used as the
  constant-volatility reference.
* Market-data pipeline (yfinance) and SLSQP least-squares calibration.

Run standalone to write heston_params.txt for the C++ engine:

    python calibrate_heston.py AAPL
"""
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.stats import norm

warnings.filterwarnings("ignore")

PARAM_NAMES = ("kappa", "theta", "sigma", "rho", "v0")
DEFAULT_RATE = 0.04
DEFAULT_GUESS = (2.0, 0.04, 0.3, -0.5, 0.04)
PARAM_BOUNDS = (
    (0.01, 10.0),   # kappa (mean reversion speed)
    (0.001, 1.0),   # theta (long-term variance)
    (0.01, 2.0),    # sigma (vol of vol)
    (-0.99, 0.99),  # rho   (spot/variance correlation)
    (0.001, 1.0),   # v0    (initial variance)
)

# Gauss-Legendre nodes/weights on [-1, 1], used panel-by-panel.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
_PANEL_WIDTH = 25.0          # resolves oscillations e^{iu ln(S/K)} for |ln(S/K)| up to ~1.5
_U_PROBE = np.geomspace(0.5, 2e4, 120)


# =====================================================================
# 1. THE HESTON MATH (semi-analytical European pricer)
# =====================================================================
def _heston_cf(u, T, r, kappa, theta, sigma, rho, v0):
    """Characteristic function of ln(S_T / S0) under Q (u may be complex).

    Uses the Albrecher et al. ("little Heston trap") branch, which is
    continuous in u and therefore safe for numerical integration.
    """
    iu = 1j * u
    B = kappa - rho * sigma * iu
    d = np.sqrt(B * B + sigma ** 2 * (iu + u * u))
    g = (B - d) / (B + d)
    e = np.exp(-d * T)
    C = r * iu * T + (kappa * theta / sigma ** 2) * ((B - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    D = ((B - d) / sigma ** 2) * ((1.0 - e) / (1.0 - g * e))
    return np.exp(C + D * v0)


def _integration_grid(T, r, kappa, theta, sigma, rho, v0):
    """Nodes and weights for the Fourier integrals on [0, u_max].

    u_max is found from the characteristic function itself: it decays like a
    Gaussian when vol-of-vol is small but only exponentially when it is large,
    so a fixed cut-off truncates the deep-OTM wings.
    """
    mag = np.abs(_heston_cf(_U_PROBE, T, r, kappa, theta, sigma, rho, v0)) / _U_PROBE
    small = np.flatnonzero(mag < 1e-12)
    u_max = float(np.clip(_U_PROBE[small[0]] if len(small) else _U_PROBE[-1], 100.0, _U_PROBE[-1]))
    n_panels = int(np.ceil(u_max / _PANEL_WIDTH))
    half = 0.5 * u_max / n_panels
    centers = half * (2 * np.arange(n_panels) + 1)
    u = (centers[:, None] + half * _GL_X[None, :]).ravel()
    w = np.tile(half * _GL_W, n_panels)
    return u, w


def heston_call_price(S0, K, T, r, kappa, theta, sigma, rho, v0):
    """European call under Heston. K may be a scalar or an array."""
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))
    u, w = _integration_grid(T, r, kappa, theta, sigma, rho, v0)

    psi2 = _heston_cf(u, T, r, kappa, theta, sigma, rho, v0)
    # P1 uses the share measure: phi(u - i) / phi(-i), with phi(-i) = exp(rT).
    psi1 = _heston_cf(u - 1j, T, r, kappa, theta, sigma, rho, v0) / np.exp(r * T)

    phase = np.exp(1j * np.outer(np.log(S0 / K_arr), u))  # e^{iu ln(S0/K)}
    denom = 1j * u
    P1 = 0.5 + (phase * psi1 / denom).real @ w / np.pi
    P2 = 0.5 + (phase * psi2 / denom).real @ w / np.pi

    disc_K = K_arr * np.exp(-r * T)
    price = S0 * P1 - disc_K * P2
    # Clip quadrature noise to the no-arbitrage band.
    price = np.clip(price, np.maximum(S0 - disc_K, 0.0), S0)
    return price if np.ndim(K) else float(price[0])


def heston_put_price(S0, K, T, r, kappa, theta, sigma, rho, v0):
    """European put via put-call parity."""
    call = heston_call_price(S0, K, T, r, kappa, theta, sigma, rho, v0)
    return call - S0 + np.asarray(K, dtype=float) * np.exp(-r * T)


def heston_price(S0, K, T, r, params, kind="call"):
    """Convenience wrapper taking a parameter dict/sequence (kappa, theta, sigma, rho, v0)."""
    p = [params[n] for n in PARAM_NAMES] if isinstance(params, dict) else list(params)
    fn = heston_call_price if kind == "call" else heston_put_price
    return fn(S0, K, T, r, *p)


# =====================================================================
# 2. BLACK-SCHOLES REFERENCE
# =====================================================================
def bs_price(S, K, T, r, vol, kind="call"):
    S, K = np.asarray(S, dtype=float), np.asarray(K, dtype=float)
    sqT = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * vol * vol) * T) / (vol * sqT)
    d2 = d1 - vol * sqT
    if kind == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_greeks(S, K, T, r, vol, kind="call"):
    """Analytical BSM Greeks.

    Vega is reported per unit of *variance* (dV/dv, v = vol^2) so that it is
    directly comparable with the Heston v0-vega produced by the C++ engine.
    Theta is per year, matching the engine's convention.
    """
    sqT = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * vol * vol) * T) / (vol * sqT)
    d2 = d1 - vol * sqT
    pdf = norm.pdf(d1)
    disc = np.exp(-r * T)
    gamma = pdf / (S * vol * sqT)
    vega_sigma = S * pdf * sqT
    if kind == "call":
        delta = norm.cdf(d1)
        theta = -S * pdf * vol / (2 * sqT) - r * K * disc * norm.cdf(d2)
        rho = K * T * disc * norm.cdf(d2)
    else:
        delta = norm.cdf(d1) - 1.0
        theta = -S * pdf * vol / (2 * sqT) + r * K * disc * norm.cdf(-d2)
        rho = -K * T * disc * norm.cdf(-d2)
    return {
        "Delta": float(delta),
        "Gamma": float(gamma),
        "Vega": float(vega_sigma / (2.0 * vol)),
        "Theta": float(theta),
        "Rho": float(rho),
    }


def implied_vol(price, S, K, T, r, kind="call"):
    """Black-Scholes implied volatility (NaN when outside the no-arbitrage band)."""
    disc_K = K * np.exp(-r * T)
    lower = max(S - disc_K, 0.0) if kind == "call" else max(disc_K - S, 0.0)
    upper = S if kind == "call" else disc_K
    if not np.isfinite(price) or price <= lower + 1e-8 or price >= upper - 1e-8:
        return np.nan
    try:
        return brentq(lambda v: float(bs_price(S, K, T, r, v, kind)) - price, 1e-4, 5.0, xtol=1e-8)
    except ValueError:
        return np.nan


# =====================================================================
# 3. MARKET DATA (yfinance)
# =====================================================================
def _yf():
    import yfinance as yf  # imported lazily so the math is usable offline
    return yf


def get_spot(ticker_symbol):
    hist = _yf().Ticker(ticker_symbol).history(period="5d")
    closes = hist["Close"].dropna() if not hist.empty else []
    if len(closes) == 0:
        raise ValueError(f"No price history found for '{ticker_symbol}'.")
    return float(closes.iloc[-1])


def list_expiries(ticker_symbol):
    expiries = list(_yf().Ticker(ticker_symbol).options)
    if not expiries:
        raise ValueError(f"'{ticker_symbol}' has no listed options.")
    return expiries


def fetch_risk_free_rate(default=DEFAULT_RATE):
    """13-week US T-bill yield (^IRX), as a decimal. Falls back to `default`."""
    try:
        hist = _yf().Ticker("^IRX").history(period="5d")["Close"].dropna()
        rate = float(hist.iloc[-1]) / 100.0
        return rate if 0.0 <= rate < 0.25 else default
    except Exception:
        return default


def year_fraction_to(expiry):
    """Years from now until 16:00 New York time on `expiry` (floored at one day)."""
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    close = pd.Timestamp(expiry) + pd.Timedelta(hours=16)
    return max((close - now).total_seconds() / (365.0 * 24 * 3600), 1.0 / 365.0)


def pick_expiries(expiries, targets=(30, 60, 90, 180), min_days=14):
    """Choose a spread of expiries (nearest to each target tenor, in days)."""
    today = pd.Timestamp.now().normalize()
    days = {e: (pd.Timestamp(e) - today).days for e in expiries}
    eligible = [e for e in expiries if days[e] >= min_days] or list(expiries)[-1:]
    picked = []
    for t in targets:
        best = min(eligible, key=lambda e: abs(days[e] - t))
        if best not in picked:
            picked.append(best)
    return sorted(picked, key=lambda e: days[e])


def _chain_slice(ticker, expiry, S0, band, r):
    calls = ticker.option_chain(expiry).calls.copy()
    for col in ("bid", "ask", "lastPrice", "volume", "openInterest"):
        calls[col] = pd.to_numeric(calls.get(col, 0.0), errors="coerce").fillna(0.0)
    liquid = (calls["volume"] > 0) | (calls["openInterest"] > 0)
    in_band = calls["strike"].between(S0 * (1 - band), S0 * (1 + band))
    quoted = (calls["bid"] > 0) & (calls["ask"] >= calls["bid"])

    # Prefer bid/ask mids; outside market hours Yahoo often blanks the quotes,
    # in which case fall back to the last traded price.
    chosen = calls[liquid & quoted & in_band]
    quote_type = "mid"
    if len(chosen) < 3:
        chosen = calls[liquid & in_band & (calls["lastPrice"] > 0)]
        quote_type = "last"

    T = year_fraction_to(expiry)
    mids = (chosen["bid"] + chosen["ask"]) / 2.0
    md = pd.DataFrame({
        "Expiry": expiry,
        "T": T,
        "Strike": chosen["strike"].astype(float).values,
        "Market_Price": (mids if quote_type == "mid" else chosen["lastPrice"]).values,
        "Quote": quote_type,
        "Bid": chosen["bid"].values,
        "Ask": chosen["ask"].values,
        "Volume": chosen["volume"].values,
        "Open_Interest": chosen["openInterest"].values,
    })
    md["Market_IV"] = [implied_vol(p, S0, k, T, r, "call") for p, k in zip(md["Market_Price"], md["Strike"])]
    return md


def fetch_market_data(ticker_symbol, expiries=None, band=0.10, r=DEFAULT_RATE):
    """Pull call chains and keep liquid strikes within +/- `band` of spot.

    `expiries` may be one expiry string, a list, or None (a spread of tenors is
    picked automatically). Using several maturities is what lets the optimiser
    separate kappa (speed) from theta (level); a single smile cannot.

    Returns (S0, DataFrame[Expiry, T, Strike, Market_Price, Quote, Bid, Ask,
    Volume, Open_Interest, Market_IV]).
    """
    ticker = _yf().Ticker(ticker_symbol)
    S0 = get_spot(ticker_symbol)
    listed = list(ticker.options)
    if not listed:
        raise ValueError(f"'{ticker_symbol}' has no listed options.")
    if expiries is None:
        expiries = pick_expiries(listed)
    elif isinstance(expiries, str):
        expiries = [expiries]
    missing = [e for e in expiries if e not in listed]
    if missing:
        raise ValueError(f"Expiry {', '.join(missing)} is not listed for {ticker_symbol}.")

    slices = [_chain_slice(ticker, e, S0, band, r) for e in expiries]
    slices = [s for s in slices if len(s) >= 3]
    md = pd.concat(slices, ignore_index=True) if slices else pd.DataFrame()
    if len(md) < 3:
        raise ValueError(
            f"Too few liquid calls within ±{band:.0%} of spot for {ticker_symbol}. "
            "Try a wider strike window, other expiries, or a more liquid ticker."
        )
    return S0, md.sort_values(["T", "Strike"]).reset_index(drop=True)


# =====================================================================
# 4. THE OPTIMISATION ENGINE
# =====================================================================
def _groups(market_data):
    return [(float(T), g["Strike"].to_numpy(float), g["Market_Price"].to_numpy(float))
            for T, g in market_data.groupby("T", sort=True)]


def model_prices(market_data, S0, r, params):
    """Heston call prices aligned with the rows of `market_data`."""
    out = pd.Series(np.nan, index=market_data.index)
    for T, g in market_data.groupby("T"):
        out.loc[g.index] = heston_call_price(S0, g["Strike"].to_numpy(float), float(T), r, *params)
    return out.to_numpy()


def objective_function(params, groups, S0, r):
    """Mean squared error between market and Heston call prices."""
    sq, n = 0.0, 0
    for T, strikes, prices in groups:
        diff = heston_call_price(S0, strikes, T, r, *params) - prices
        sq += float(np.dot(diff, diff))
        n += len(diff)
    err = sq / n
    return err if np.isfinite(err) else 1e6


def calibrate(market_data, S0, r, T=None, initial_guess=None, enforce_feller=False):
    """Fit (kappa, theta, sigma, rho, v0) to market call prices with SLSQP.

    `market_data` needs Strike and Market_Price columns, plus a T column
    (years) for multi-maturity data; otherwise pass a single `T`.

    The Feller condition 2*kappa*theta >= sigma^2 can be imposed as a smooth
    inequality constraint. It is off by default: equity smiles usually need a
    vol-of-vol that violates it, and forcing it drives theta to its bound.
    """
    md = market_data.copy()
    if "T" not in md:
        md["T"] = T
    groups = _groups(md)

    if initial_guess is None:
        guess = list(DEFAULT_GUESS)
        if "Market_IV" in md:
            iv = md["Market_IV"].to_numpy(float)
            ok = np.isfinite(iv)
            if ok.any():
                strikes, Ts = md["Strike"].to_numpy(float)[ok], md["T"].to_numpy(float)[ok]
                short = Ts == Ts.min()
                atm_short = iv[ok][short][np.argmin(np.abs(strikes[short] - S0))]
                atm_long = iv[ok][np.argmin(np.abs(strikes - S0) + 1e3 * (Ts != Ts.max()))]
                guess[4] = float(np.clip(atm_short ** 2, 0.002, 0.9))   # v0
                guess[1] = float(np.clip(atm_long ** 2, 0.002, 0.9))    # theta
                if enforce_feller:
                    guess[2] = float(min(guess[2], 0.9 * np.sqrt(2 * guess[0] * guess[1])))
        initial_guess = guess

    constraints = [{"type": "ineq", "fun": lambda p: 2 * p[0] * p[1] - p[2] ** 2}] if enforce_feller else []
    res = minimize(
        objective_function, initial_guess, args=(groups, S0, r),
        method="SLSQP", bounds=PARAM_BOUNDS, constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    params = dict(zip(PARAM_NAMES, map(float, res.x)))

    md["Model_Price"] = model_prices(md, S0, r, res.x)
    md["Error"] = md["Model_Price"] - md["Market_Price"]
    md["Model_IV"] = [implied_vol(p, S0, k, t, r, "call")
                      for p, k, t in zip(md["Model_Price"], md["Strike"], md["T"])]

    at_bound = [n for (n, v), (lo, hi) in zip(params.items(), PARAM_BOUNDS)
                if np.isclose(v, lo, rtol=0, atol=1e-6 * max(1, abs(lo))) or np.isclose(v, hi, rtol=0, atol=1e-6 * max(1, abs(hi)))]
    return {
        "params": params,
        "S0": float(S0),
        "r": float(r),
        "T": float(md["T"].max()),
        "rmse": float(np.sqrt(np.mean(md["Error"] ** 2))),
        "feller": 2 * params["kappa"] * params["theta"] - params["sigma"] ** 2,
        "at_bound": at_bound,
        "success": bool(res.success),
        "message": str(res.message),
        "iterations": int(res.nit),
        "market_data": md,
    }


def save_params(params, S0, r, path="heston_params.txt"):
    """Write the handoff file read by the C++ engine (kappa theta sigma rho v0 S0 r)."""
    with open(path, "w") as f:
        f.write("".join(f"{params[n]}\n" for n in PARAM_NAMES) + f"{S0}\n{r}\n")


def calibrate_to_market(ticker_symbol, expiries=None, band=0.10, r=None, enforce_feller=False):
    """Full pipeline: fetch data, calibrate, return result dict (adds ticker/expiries)."""
    if r is None:
        r = fetch_risk_free_rate()
    S0, md = fetch_market_data(ticker_symbol, expiries, band, r)
    result = calibrate(md, S0, r, enforce_feller=enforce_feller)
    result.update(ticker=ticker_symbol.upper(), expiries=sorted(md["Expiry"].unique(), key=str),
                  calibrated_at=datetime.now().isoformat(timespec="seconds"))
    return result


if __name__ == "__main__":
    # If the user provides a ticker in the terminal, use it. Otherwise default to AAPL.
    ticker_symbol = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    print(f"Fetching live market data for {ticker_symbol}...")
    res = calibrate_to_market(ticker_symbol)
    p = res["params"]
    print(f"Target Expiration Dates: {', '.join(res['expiries'])}")
    print(f"Found {len(res['market_data'])} valid option contracts for calibration.")
    print("\n--- HESTON CALIBRATION " + ("SUCCESSFUL" if res["success"] else "FINISHED (" + res["message"] + ")") + " ---")
    print(f"Kappa (Mean Reversion) : {p['kappa']:.4f}")
    print(f"Theta (Long Term Var)  : {p['theta']:.4f}")
    print(f"Sigma (Vol of Vol)     : {p['sigma']:.4f}")
    print(f"Rho   (Correlation)    : {p['rho']:.4f}")
    print(f"v0    (Initial Var)    : {p['v0']:.4f}")
    print(f"RMSE                   : ${res['rmse']:.4f}")
    save_params(p, res["S0"], res["r"])
    print("\nMarket reality exported to heston_params.txt for C++ Engine.")
