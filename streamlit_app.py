"""
Options Pricing Engine — Streamlit front end.

    streamlit run streamlit_app.py

Python calibrates the Heston model to a live options chain (or takes manual
parameters); the C++ engine prices the contract under Black-Scholes, CRR
binomial (European + American), Heston Monte Carlo and the Heston 2D FDM
solver, and computes the Greeks.
"""
import json
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import calibrate_heston as ch
from engine import EngineError, ensure_engine, read_params_file, run_engine

st.set_page_config(page_title="Options Pricing Engine", page_icon="📈", layout="wide")

PARAM_INFO = {
    "kappa": ("κ", "Mean-reversion speed of variance"),
    "theta": ("θ", "Long-run variance"),
    "sigma": ("σ", "Volatility of variance (vol of vol)"),
    "rho": ("ρ", "Spot / variance correlation"),
    "v0": ("v₀", "Initial (spot) variance"),
}
DEFAULT_MODEL = {"kappa": 2.0, "theta": 0.04, "sigma": 0.3, "rho": -0.6, "v0": 0.04, "S0": 100.0, "r": 0.04}


# ---------------------------------------------------------------------------
# Chart styling: fixed entity colours (Heston = slot 1, Market = slot 2,
# Black-Scholes = slot 3), selected per light/dark theme.
# ---------------------------------------------------------------------------
def theme_colors():
    mode = "light"
    try:
        mode = st.context.theme.type or "light"
    except Exception:
        pass
    if mode == "dark":
        return {"heston": "#338ced", "market": "#e76624", "bsm": "#00a888",
                "ref": "#9c9c9c", "text2": "#9c9c9c", "surface": "#0e1117", "grid": "#303030"}
    return {"heston": "#257de0", "market": "#f47230", "bsm": "#00b894",
            "ref": "#666666", "text2": "#666666", "surface": "#ffffff", "grid": "#e7e7e7"}


def style_fig(fig, xtitle, ytitle, height=380, hovermode="x unified"):
    c = theme_colors()
    fig.update_layout(
        height=height, hovermode=hovermode, margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        xaxis_title=xtitle, yaxis_title=ytitle,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=c["grid"])
    fig.update_yaxes(gridcolor=c["grid"], zeroline=False)
    return fig


def end_labels(fig, x, labels, y_span):
    """Direct labels at the right end of lines, in secondary ink (identity stays with the line).

    `labels` is [(y, text), ...]; labels closer than ~6% of the y-span are pushed apart.
    """
    min_gap = 0.06 * (y_span or 1.0)
    placed = []
    for y, text in sorted(labels, key=lambda t: t[0]):
        if placed and y - placed[-1] < min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor="left", xshift=6,
                           font=dict(color=theme_colors()["text2"], size=12))


def money(x, digits=4):
    return "—" if x is None or not np.isfinite(x) else f"${x:,.{digits}f}"


# ---------------------------------------------------------------------------
# Cached work
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Compiling the C++ pricing engine…")
def engine_ready():
    return str(ensure_engine())


@st.cache_data(ttl=900, show_spinner=False)
def cached_expiries(ticker):
    return ch.list_expiries(ticker)


@st.cache_data(ttl=900, show_spinner=False)
def cached_rate():
    return ch.fetch_risk_free_rate(default=None)


@st.cache_data(ttl=600, show_spinner=False)
def cached_calibration(ticker, expiries, band, r, enforce_feller):
    return ch.calibrate_to_market(ticker, expiries=list(expiries), band=band, r=r, enforce_feller=enforce_feller)


@st.cache_data(max_entries=64, show_spinner=False)
def cached_engine(**kwargs):
    return run_engine(**kwargs)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
ss = st.session_state
if "model" not in ss:
    ss.model = read_params_file() or dict(DEFAULT_MODEL)
    ss.model_source = "heston_params.txt" if read_params_file() else "Default parameters"
    ss.calib = None
    ss.result = None
    ss.strike = round(ss.model["S0"], 2)
if "pending_strike" in ss:          # applied before the widget is created
    ss.strike = ss.pop("pending_strike")

# ---------------------------------------------------------------------------
# Sidebar — 1. market model
# ---------------------------------------------------------------------------
sb = st.sidebar
sb.title("📈 Pricing Engine")
sb.subheader("1 · Market model")
source = sb.radio("Parameter source", ["Calibrate to live market", "Enter manually"],
                  key="source", horizontal=True, label_visibility="collapsed")

if source == "Calibrate to live market":
    ticker = sb.text_input("Ticker", value="AAPL", help="Any optionable US ticker, e.g. AAPL, SPY, TSLA, NVDA").upper().strip()
    expiries, exp_error = [], None
    if ticker:
        try:
            expiries = cached_expiries(ticker)
        except Exception as exc:  # network / unknown ticker
            exp_error = str(exc) or exc.__class__.__name__
    if exp_error:
        sb.error(f"Could not load options for **{ticker}**: {exp_error}")

    def _fmt_exp(e):
        days = (pd.Timestamp(e).date() - date.today()).days
        return f"{e}  ({days}d)"

    # Default: a spread of tenors (~1, 2, 3 and 6 months). Several maturities are
    # needed to tell mean-reversion speed (κ) apart from the long-run level (θ).
    chosen = sb.multiselect("Calibration expiries", expiries, default=ch.pick_expiries(expiries) if expiries else [],
                            format_func=_fmt_exp, disabled=not expiries, max_selections=6, key=f"exp_{ticker}",
                            help="Use 3–4 expiries spread over the term structure for a stable fit.")
    band = sb.slider("Strike window around spot", 5, 30, 10, step=5, format="±%d%%") / 100
    live_rate = sb.toggle("Live risk-free rate (13-week T-bill)", value=True)
    if live_rate:
        r_live = cached_rate()
        if r_live is None:
            sb.caption("Live rate unavailable — using 4.00%.")
            r_live = ch.DEFAULT_RATE
        else:
            sb.caption(f"^IRX: {r_live:.2%}")
        r_input = r_live
    else:
        r_input = sb.number_input("Risk-free rate (%)", value=4.0, step=0.25, format="%.2f") / 100
    enforce_feller = sb.checkbox("Enforce Feller condition (2κθ ≥ σ²)", value=False,
                                 help="Keeps variance strictly positive, but equity smiles usually need a larger "
                                      "vol-of-vol than Feller allows, so forcing it worsens the fit.")

    if sb.button("Calibrate", type="primary", disabled=not chosen, width="stretch"):
        with st.spinner(f"Fetching {len(chosen)} {ticker} option chain(s) and calibrating Heston…"):
            try:
                res = cached_calibration(ticker, tuple(chosen), band, float(r_input), enforce_feller)
            except Exception as exc:
                sb.error(f"Calibration failed: {exc}")
            else:
                ss.calib = res
                ss.model = {**res["params"], "S0": res["S0"], "r": res["r"]}
                n_exp = len(res["expiries"])
                ss.model_source = (f"{res['ticker']} calibration · {n_exp} expir{'y' if n_exp == 1 else 'ies'} "
                                   f"({res['expiries'][0]} → {res['expiries'][-1]})")
                ss.pending_strike = round(res["S0"], 2)
                ss.result = None                    # re-price automatically with the new model
                for k in list(ss.keys()):           # reset manual widgets to the new values
                    if str(k).startswith("w_"):
                        del ss[k]
                st.rerun()
    if ss.calib:
        c = ss.calib
        sb.success(f"Using {c['ticker']} calibration · RMSE {money(c['rmse'])}")
else:
    m = ss.model
    col_a, col_b = sb.columns(2)
    S0_in = col_a.number_input("Spot S₀", min_value=0.01, value=float(m["S0"]), step=1.0, format="%.2f", key="w_S0")
    r_in = col_b.number_input("Rate r (%)", value=float(m["r"]) * 100, step=0.25, format="%.2f", key="w_r") / 100
    vals = {}
    specs = {"kappa": (0.01, 20.0, 0.1), "theta": (0.0005, 2.0, 0.005), "sigma": (0.01, 3.0, 0.05),
             "rho": (-0.99, 0.99, 0.05), "v0": (0.0005, 2.0, 0.005)}
    cols = sb.columns(2)
    for i, (name, (lo, hi, step)) in enumerate(specs.items()):
        sym, desc = PARAM_INFO[name]
        vals[name] = cols[i % 2].number_input(f"{sym}  {name}", min_value=lo, max_value=hi,
                                              value=float(np.clip(m[name], lo, hi)), step=step,
                                              format="%.4f", help=desc, key=f"w_{name}")
    new_model = {**vals, "S0": S0_in, "r": r_in}
    if any(not np.isclose(new_model[k], ss.model[k], rtol=1e-6, atol=1e-6) for k in new_model):
        ss.model = new_model
        ss.model_source = "Manual parameters"
    feller = 2 * vals["kappa"] * vals["theta"] - vals["sigma"] ** 2
    if feller < 0:
        sb.warning(f"Feller condition violated (2κθ − σ² = {feller:.4f}): variance can hit zero.")

model = ss.model

# ---------------------------------------------------------------------------
# Sidebar — 2. contract & 3. engine settings
# ---------------------------------------------------------------------------
sb.subheader("2 · Contract")
option_type = sb.radio("Option type", ["Put", "Call"], horizontal=True).lower()
col_k, col_d = sb.columns(2)
strike = col_k.number_input("Strike K", min_value=0.01, step=1.0, format="%.2f", key="strike")
days = col_d.number_input("Days to expiry", min_value=1, max_value=1825, value=30, step=1)
T = days / 365.0
sb.caption(f"Moneyness K/S₀ = {strike / model['S0']:.3f} · T = {T:.4f}y")

sb.subheader("3 · Engine settings")
with sb.expander("Numerical settings"):
    mc_paths = st.select_slider("Monte Carlo paths", [10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000],
                                value=100_000, format_func=lambda n: f"{n:,}")
    mc_steps = st.slider("Monte Carlo time steps", 10, 365, 30)
    tree_steps = st.select_slider("Binomial steps", [100, 250, 500, 1000, 2000, 5000], value=1000)
    g1, g2 = st.columns(2)
    ns = g1.number_input("FDM spot nodes", 20, 400, 100, step=10)
    nv = g2.number_input("FDM variance nodes", 10, 200, 50, step=10)
    vmax = st.number_input("FDM variance ceiling", 0.1, 4.0, 1.0, step=0.1,
                           help="Upper edge of the variance grid. Lowering it towards ~5× v₀ gives finer variance resolution.")
    st.caption("FDM time steps are raised automatically to keep the explicit scheme stable; "
               "cost grows roughly with spot-nodes³ × variance-nodes.")
compute_greeks = sb.toggle("Compute Greeks (9 FDM solves)", value=True)

engine_kwargs = dict(
    S0=float(model["S0"]), r=float(model["r"]), kappa=float(model["kappa"]), theta=float(model["theta"]),
    sigma=float(model["sigma"]), rho=float(model["rho"]), v0=float(model["v0"]),
    strike=float(strike), T=float(T), option_type=option_type,
    mc_paths=int(mc_paths), mc_steps=int(mc_steps), tree_steps=int(tree_steps),
    ns=int(ns), nv=int(nv), vmax=float(vmax), greeks=bool(compute_greeks),
)
run_clicked = sb.button("Price option", type="primary", width="stretch")


def price_now():
    try:
        engine_ready()
        with st.spinner("Running the C++ engine…"):
            out = cached_engine(**engine_kwargs)
    except EngineError as exc:
        st.error(str(exc))
        return
    p = {k: engine_kwargs[k] for k in ("kappa", "theta", "sigma", "rho", "v0")}
    out["heston_exact"] = float(ch.heston_price(engine_kwargs["S0"], engine_kwargs["strike"], T,
                                                engine_kwargs["r"], p, option_type))
    out["bsm_greeks"] = ch.bs_greeks(engine_kwargs["S0"], engine_kwargs["strike"], T, engine_kwargs["r"],
                                     np.sqrt(engine_kwargs["v0"]), option_type)
    out["source"] = ss.model_source
    ss.result = {"kwargs": dict(engine_kwargs), "out": out}


if run_clicked or ss.result is None:
    price_now()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Quantitative Options Pricing Engine")
st.caption("Heston stochastic volatility · Python calibration + C++ numerical core "
           "(Black-Scholes, CRR binomial, Monte Carlo, 2D finite differences)")

h = st.columns(5)
h[0].metric("Spot S₀", money(model["S0"], 2))
h[1].metric("Risk-free rate", f"{model['r']:.2%}")
h[2].metric("Spot vol √v₀", f"{np.sqrt(model['v0']):.2%}")
h[3].metric("Long-run vol √θ", f"{np.sqrt(model['theta']):.2%}")
h[4].metric("Correlation ρ", f"{model['rho']:+.3f}")
st.caption(f"Model source: **{ss.model_source}**")

result = ss.result
if result and result["kwargs"] != engine_kwargs:
    st.info("Inputs have changed since the last run — click **Price option** in the sidebar to refresh.", icon="🔄")

tab_price, tab_greeks, tab_calib, tab_profile, tab_about = st.tabs(
    ["Pricing", "Greeks", "Calibration", "Price profile", "Methodology"])

# ---------------------------------------------------------------------------
# Pricing tab
# ---------------------------------------------------------------------------
with tab_price:
    if not result:
        st.warning("No results yet — check the inputs and click **Price option**.")
    else:
        out, kw = result["out"], result["kwargs"]
        pr = out["prices"]
        exact = out["heston_exact"]
        mc, mc_se = pr["heston_mc"]["price"], pr["heston_mc"]["std_error"]
        st.subheader(f"{kw['option_type'].title()} · K = {money(kw['strike'], 2)} · {kw['T'] * 365:.0f} days")

        rows = [
            ("Black-Scholes", "European", "Constant √v₀", pr["bsm"]["price"], None, pr["bsm"]["ms"], "bsm"),
            ("Binomial CRR", "European", "Constant √v₀", pr["binomial_european"]["price"], None, pr["binomial_european"]["ms"], "bsm"),
            ("Binomial CRR", "American", "Constant √v₀", pr["binomial_american"]["price"], None, pr["binomial_american"]["ms"], "bsm"),
            ("Heston semi-analytic", "European", "Stochastic", exact, None, None, "heston"),
            ("Heston Monte Carlo", "European", "Stochastic", mc, mc_se, pr["heston_mc"]["ms"], "heston"),
            ("Heston FDM", "American", "Stochastic", pr["heston_fdm"]["price"], None, pr["heston_fdm"]["ms"], "heston"),
        ]
        cols = st.columns(3)
        for i, (name, ex, _, price, se, _, _) in enumerate(rows):
            delta = None if name == "Heston semi-analytic" else f"{price - exact:+.4f} vs Heston exact"
            label = f"{name} ({ex})" + (f" ± {1.96 * se:.4f}" if se else "")
            cols[i % 3].metric(label, money(price), delta, delta_color="off", delta_arrow="off", border=True)

        c = theme_colors()
        fig = go.Figure()
        for family, color, legend in (("bsm", c["bsm"], "Constant volatility"), ("heston", c["heston"], "Heston stochastic volatility")):
            sel = [r_ for r_ in rows if r_[6] == family]
            fig.add_trace(go.Scatter(
                x=[r_[3] for r_ in sel], y=[f"{r_[0]} ({r_[1]})" for r_ in sel], mode="markers", name=legend,
                marker=dict(size=12, color=color, line=dict(width=2, color=c["surface"])),
                error_x=dict(type="data", array=[1.96 * r_[4] if r_[4] else 0 for r_ in sel], visible=True,
                             color=color, thickness=2, width=6),
                hovertemplate="%{y}<br>$%{x:.4f}<extra></extra>",
            ))
        fig.update_yaxes(autorange="reversed", categoryorder="array",
                         categoryarray=[f"{r_[0]} ({r_[1]})" for r_ in rows])
        style_fig(fig, "Option price ($)", None, height=320, hovermode="closest")
        st.plotly_chart(fig, width="stretch", theme="streamlit")
        st.caption("Bars on Monte Carlo show the 95% confidence interval. "
                   "The x-axis is zoomed to the spread between models.")

        am_tree = pr["binomial_american"]["price"] - pr["binomial_european"]["price"]
        am_fdm = pr["heston_fdm"]["price"] - exact
        z = (mc - exact) / mc_se if mc_se else np.nan
        i1, i2, i3 = st.columns(3)
        i1.metric("Stochastic-vol effect (Heston exact − BSM)", f"{exact - pr['bsm']['price']:+.4f}", border=True)
        i2.metric("Early-exercise premium, binomial", f"{am_tree:+.4f}", border=True)
        i3.metric("MC vs exact (standard errors)", f"{z:+.2f} σ", border=True,
                  help="|z| < 2 means Monte Carlo agrees with the semi-analytic price within noise.")
        st.caption(f"FDM − Heston exact: {am_fdm:+.4f}. The FDM figure includes the early-exercise premium "
                   "and the discretisation error of the 2D grid; refine the grid under *Numerical settings* to see it converge.")

        table = pd.DataFrame([{
            "Model": r_[0], "Exercise": r_[1], "Volatility": r_[2], "Price": r_[3],
            "95% CI ±": 1.96 * r_[4] if r_[4] else None, "Runtime (ms)": r_[5],
        } for r_ in rows])
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"Price": st.column_config.NumberColumn(format="$%.4f"),
                                    "95% CI ±": st.column_config.NumberColumn(format="%.4f"),
                                    "Runtime (ms)": st.column_config.NumberColumn(format="%.1f")})
        cfg = out["config"]
        st.caption(f"FDM grid: {cfg['ns']} × {cfg['nv']} nodes, {cfg['nt']:,} time steps "
                   f"(S ≤ {cfg['smax']:,.2f}, v ≤ {cfg['vmax']:.2f}). "
                   f"Monte Carlo: {cfg['mc_paths']:,} paths × {cfg['mc_steps']} steps.")
        st.download_button("Download results (JSON)", json.dumps(out, indent=2, default=float),
                           file_name="pricing_results.json", mime="application/json")

# ---------------------------------------------------------------------------
# Greeks tab
# ---------------------------------------------------------------------------
with tab_greeks:
    if not result:
        st.warning("No results yet.")
    elif not result["out"].get("greeks"):
        st.info("Greeks were switched off for the last run. Enable **Compute Greeks** in the sidebar and re-price.")
    else:
        hg, bg = result["out"]["greeks"], result["out"]["bsm_greeks"]
        # (display scale, unit, interpretation)
        spec = {
            "Delta": (1.0, "per $1 spot", "Directional exposure"),
            "Gamma": (1.0, "per $1 spot, per $1", "Convexity: change in Delta"),
            "Vega": (0.01, "per +0.01 variance", "Exposure to the variance level (v₀)"),
            "Theta": (1 / 365, "per calendar day", "Time decay"),
            "Rho": (0.01, "per +1% rate", "Interest-rate exposure"),
        }
        cols = st.columns(5)
        for col, (g, (scale, unit, _)) in zip(cols, spec.items()):
            col.metric(g, f"{hg[g] * scale:,.4f}", f"BSM {bg[g] * scale:,.4f}", delta_color="off",
                       delta_arrow="off", help=unit, border=True)
        df = pd.DataFrame([{
            "Greek": g, "Heston FDM (American)": hg[g] * s, "Black-Scholes (European, σ=√v₀)": bg[g] * s,
            "Unit": u, "Meaning": m_,
        } for g, (s, u, m_) in spec.items()])
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={c_: st.column_config.NumberColumn(format="%.5f")
                                    for c_ in ("Heston FDM (American)", "Black-Scholes (European, σ=√v₀)")})
        st.caption(
            "Heston Greeks are central finite differences around the FDM solver: spot bumped by "
            "max(1% of S₀, one grid cell), v₀ by ±0.01, r by ±100 bp, and maturity by one day. "
            "Vega is with respect to *initial variance*; the BSM column is converted to the same unit "
            f"(dV/dv = dV/dσ ÷ 2σ). Greeks runtime: {hg['ms']:,.0f} ms.")

# ---------------------------------------------------------------------------
# Calibration tab
# ---------------------------------------------------------------------------
with tab_calib:
    cal = ss.calib
    if not cal:
        st.info("Choose **Calibrate to live market** in the sidebar, pick a ticker and expiry, and click "
                "**Calibrate** to fit the Heston model to the live options chain.")
    else:
        md = cal["market_data"]
        k = st.columns(6)
        k[0].metric("Underlying", cal["ticker"])
        k[1].metric("Expiries", len(cal["expiries"]), f"up to {md['T'].max() * 365:.0f} days", delta_color="off",
                    delta_arrow="off")
        k[2].metric("Contracts", len(md), "last prices" if (md["Quote"] == "last").any() else "bid/ask mids",
                    delta_color="off", delta_arrow="off")
        k[3].metric("Price RMSE", money(cal["rmse"]))
        k[4].metric("Feller margin", f"{cal['feller']:+.4f}", help="2κθ − σ²; positive keeps variance away from zero.")
        k[5].metric("Optimizer", "OK" if cal["success"] else "Stopped", f"{cal['iterations']} iterations",
                    delta_color="off", delta_arrow="off", help=cal["message"])
        if cal.get("at_bound"):
            st.warning("Parameter(s) at their bound: " + ", ".join(f"{PARAM_INFO[n][0]} ({n})" for n in cal["at_bound"])
                       + ". The data cannot pin these down; try more expiries or a wider strike window.")

        pdf = pd.DataFrame([{"Parameter": f"{PARAM_INFO[n][0]} ({n})", "Value": v, "Meaning": PARAM_INFO[n][1]}
                            for n, v in cal["params"].items()])
        st.dataframe(pdf, hide_index=True, width="stretch",
                     column_config={"Value": st.column_config.NumberColumn(format="%.5f")})

        # One small multiple per expiry: market IVs (dots) against the Heston fit (line).
        c = theme_colors()
        exps = list(cal["expiries"])
        ncols = 2 if len(exps) > 1 else 1
        nrows = int(np.ceil(len(exps) / ncols))
        titles = [f"{e} · {md.loc[md['Expiry'] == e, 'T'].iloc[0] * 365:.0f} days" for e in exps]
        fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles, shared_yaxes=True,
                            horizontal_spacing=0.06, vertical_spacing=0.14)
        for i, e in enumerate(exps):
            g = md[md["Expiry"] == e]
            row, col = i // ncols + 1, i % ncols + 1
            fig.add_trace(go.Scatter(x=g["Strike"], y=g["Market_IV"] * 100, mode="markers", name="Market",
                                     legendgroup="m", showlegend=i == 0,
                                     marker=dict(size=8, color=c["market"], line=dict(width=2, color=c["surface"])),
                                     customdata=np.c_[g["Market_Price"], g["Model_Price"]],
                                     hovertemplate="K %{x}<br>Market IV %{y:.2f}%<br>Mid $%{customdata[0]:.3f}<extra></extra>"),
                          row=row, col=col)
            fig.add_trace(go.Scatter(x=g["Strike"], y=g["Model_IV"] * 100, mode="lines", name="Heston fit",
                                     legendgroup="h", showlegend=i == 0, line=dict(color=c["heston"], width=2),
                                     customdata=g["Model_Price"],
                                     hovertemplate="Heston IV %{y:.2f}%<br>Model $%{customdata:.3f}<extra></extra>"),
                          row=row, col=col)
            fig.add_vline(x=cal["S0"], line=dict(color=c["ref"], width=1, dash="dot"), row=row, col=col)
            fig.update_xaxes(title_text="Strike ($)" if row == nrows else None, row=row, col=col)
        fig.update_yaxes(title_text="Implied vol (%)", col=1)
        style_fig(fig, None, None, height=320 * nrows, hovermode="closest")
        fig.update_xaxes(title_text="Strike ($)", row=nrows)
        fig.update_yaxes(title_text="Implied vol (%)", col=1)
        fig.update_layout(margin=dict(t=80), legend=dict(y=1.0 + 45 / (320 * nrows), yanchor="bottom"))
        st.markdown("**Implied-volatility smiles: market vs calibrated Heston**")
        st.plotly_chart(fig, width="stretch", theme="streamlit")
        st.caption("Dotted line marks spot. Hover a point to see the market mid and model price.")

        with st.expander("Calibration data"):
            st.dataframe(md, hide_index=True, width="stretch")
        d1, d2 = st.columns(2)
        d1.download_button("Download calibration data (CSV)", md.to_csv(index=False),
                           file_name=f"{cal['ticker']}_calibration.csv", mime="text/csv")
        params_txt = "".join(f"{cal['params'][n]}\n" for n in ch.PARAM_NAMES) + f"{cal['S0']}\n{cal['r']}\n"
        d2.download_button("Download heston_params.txt (for ./pricer)", params_txt, file_name="heston_params.txt")
        st.caption("v₀, ρ and σ are set mostly by the smile; κ and θ by how it changes across expiries, so a "
                   "single expiry leaves them weakly identified. Market data via Yahoo Finance (may be delayed).")

# ---------------------------------------------------------------------------
# Price profile tab (fast semi-analytic European curves)
# ---------------------------------------------------------------------------
with tab_profile:
    kw = engine_kwargs
    p = {k: kw[k] for k in ch.PARAM_NAMES}
    c = theme_colors()
    left, right = st.columns(2)
    with left:
        width = st.slider("Spot range", 10, 60, 30, step=5, format="±%d%%", key="spot_range")
        spots = np.linspace(kw["S0"] * (1 - width / 100), kw["S0"] * (1 + width / 100), 61)
        hest = [ch.heston_price(s, kw["strike"], T, kw["r"], p, option_type) for s in spots]
        bsm = ch.bs_price(spots, kw["strike"], T, kw["r"], np.sqrt(kw["v0"]), option_type)
        payoff = np.maximum(spots - kw["strike"], 0) if option_type == "call" else np.maximum(kw["strike"] - spots, 0)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=spots, y=payoff, mode="lines", name="Payoff at expiry",
                                 line=dict(color=c["ref"], width=1.5, dash="dash"),
                                 hovertemplate="Payoff $%{y:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=spots, y=bsm, mode="lines", name="Black-Scholes (σ = √v₀)",
                                 line=dict(color=c["bsm"], width=2), hovertemplate="BSM $%{y:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=spots, y=hest, mode="lines", name="Heston (European)",
                                 line=dict(color=c["heston"], width=2), hovertemplate="Heston $%{y:.3f}<extra></extra>"))
        fig.add_vline(x=kw["S0"], line=dict(color=c["ref"], width=1, dash="dot"))
        end_labels(fig, spots[-1], [(hest[-1], "Heston"), (bsm[-1], "BSM")],
                   max(np.max(hest), np.max(bsm), np.max(payoff)))
        style_fig(fig, "Spot price ($)", f"{option_type.title()} value ($)")
        fig.update_layout(margin=dict(r=60))
        st.markdown(f"**Value vs spot** · K = {kw['strike']:,.2f}, {days} days")
        st.plotly_chart(fig, width="stretch", theme="streamlit")
    with right:
        kwidth = st.slider("Strike range", 10, 60, 30, step=5, format="±%d%%", key="strike_range")
        ks = np.linspace(kw["S0"] * (1 - kwidth / 100), kw["S0"] * (1 + kwidth / 100), 41)
        # OTM options give the most stable implied vols: puts below spot, calls above.
        ivs = []
        for k_ in ks:
            kind = "put" if k_ < kw["S0"] else "call"
            ivs.append(ch.implied_vol(ch.heston_price(kw["S0"], k_, T, kw["r"], p, kind), kw["S0"], k_, T, kw["r"], kind))
        ivs = np.array(ivs) * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ks, y=np.full_like(ks, np.sqrt(kw["v0"]) * 100), mode="lines",
                                 name="Black-Scholes (flat √v₀)", line=dict(color=c["bsm"], width=2),
                                 hovertemplate="BSM %{y:.2f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=ks, y=ivs, mode="lines", name="Heston implied vol",
                                 line=dict(color=c["heston"], width=2), hovertemplate="Heston %{y:.2f}%<extra></extra>"))
        fig.add_vline(x=kw["S0"], line=dict(color=c["ref"], width=1, dash="dot"))
        finite = ivs[np.isfinite(ivs)]
        if len(finite):
            end_labels(fig, ks[np.isfinite(ivs)][-1], [(finite[-1], "Heston"), (np.sqrt(kw["v0"]) * 100, "BSM")],
                       np.ptp(np.r_[finite, np.sqrt(kw["v0"]) * 100]))
        style_fig(fig, "Strike ($)", "Implied volatility (%)")
        fig.update_layout(margin=dict(r=60))
        st.markdown(f"**Model-implied smile** · {days} days")
        st.plotly_chart(fig, width="stretch", theme="streamlit")
    st.caption("Curves use the semi-analytic European Heston formula, so they update instantly. "
               "Negative ρ tilts the smile down to the right (skew); larger σ deepens its curvature.")
    with st.expander("Profile data"):
        st.dataframe(pd.DataFrame({"Spot": spots, "Payoff": payoff, "Black-Scholes": bsm, "Heston": hest}),
                     hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Methodology tab
# ---------------------------------------------------------------------------
with tab_about:
    st.markdown(r"""
### Pipeline
1. **Market data** — call chains for the chosen expiries are pulled from Yahoo Finance, filtered to liquid
   strikes within the selected window around spot, and priced at bid/ask mid.
2. **Calibration** — κ, θ, σ, ρ, v₀ minimise the mean squared pricing error (SLSQP) against the
   semi-analytic Heston price, with the Feller condition $2\kappa\theta \ge \sigma^2$ as a constraint.
3. **Pricing** — the C++ engine prices the contract under every model and computes the Greeks.

### Models
| Model | Exercise | Method |
|---|---|---|
| Black-Scholes-Merton | European | Closed form with $\sigma=\sqrt{v_0}$ |
| CRR binomial tree | European & American | $u=e^{\sigma\sqrt{\Delta t}}$, backward induction, early-exercise check |
| Heston semi-analytic | European | Characteristic function, Gauss-Legendre quadrature (Python) |
| Heston Monte Carlo | European | Euler–Maruyama, log-spot, full-truncation variance, Cholesky-correlated shocks |
| Heston FDM | American | Explicit 2D scheme on $(S, v)$, central differences, four-corner cross term |

Heston dynamics:
$$dS_t = rS_t\,dt + \sqrt{v_t}S_t\,dW^1_t,\qquad dv_t=\kappa(\theta-v_t)\,dt+\sigma\sqrt{v_t}\,dW^2_t,\qquad d\langle W^1,W^2\rangle_t=\rho\,dt$$

### Reading the results
* BSM and the binomial tree use constant volatility $\sqrt{v_0}$; the gap to the Heston prices is the
  effect of stochastic volatility and the calibrated skew.
* Monte Carlo should agree with the semi-analytic Heston price within about two standard errors;
  any remaining gap is time-discretisation bias (raise the Monte Carlo time steps).
* The FDM price carries the early-exercise premium **and** grid error; compare it at a couple of grid sizes
  (e.g. 100×50 and 200×100) before relying on it. At v = 0 the solver uses the degenerate Heston PDE
  (no diffusion), which matters when the calibrated parameters violate the Feller condition.

### Caveats
* No dividends are modelled; calibrating to calls on high-yield underlyings will bias the fit.
* With one expiry, κ and θ are weakly identified; use several expiries across the term structure.
* The explicit FDM scheme is conditionally stable; the engine raises the time-step count automatically.

*For research and education only — not investment advice.*
""")
