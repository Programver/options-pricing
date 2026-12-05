#include "Greeks.h"
#include "HestonFDM.h"
#include <cmath>
#include <algorithm>
#include <future>

RiskMetrics CalculateHestonGreeks(
    double S0, const PayOff& thePayOff, double r, double v0,
    double kappa, double theta, double sigma, double rho, double T,
    int Ns, int Nv, int Nt, double Smax, double vmax) {

    // Each bumped valuation is an independent FDM solve, so run them concurrently.
    auto solve = [&, Ns, Nv, Nt, Smax, vmax](double S, double rate, double var, double mat) {
        return std::async(std::launch::async, [=, &thePayOff]() {
            return HestonFDM_Explicit(S, thePayOff, rate, var, kappa, theta, sigma, rho, mat, Ns, Nv, Nt, Smax, vmax);
        });
    };

    // 1. DELTA & GAMMA (Bump Stock Price by 1%, but never by less than one grid
    // cell: the FDM price is bilinearly interpolated, so a bump that stays inside
    // a single cell sees a straight line and Gamma collapses to zero.)
    double dS = std::max(S0 * 0.01, Smax / (Ns - 1));

    // 2. VEGA (Bump Initial Variance by 1% absolute)
    // Note: Heston Vega is sensitivity to initial variance (v0), not constant volatility.
    double dv = 0.01;
    double vDown = std::max(v0 - dv, 0.0001);

    // 3. THETA (Decay over 1 day)
    double oneDay = 1.0 / 365.0;

    // 4. RHO (Bump Risk-Free Rate by 1% absolute, i.e., 100 basis points)
    double dr = 0.01;

    auto base    = solve(S0, r, v0, T);
    auto upS     = solve(S0 + dS, r, v0, T);
    auto downS   = solve(S0 - dS, r, v0, T);
    auto upV     = solve(S0, r, v0 + dv, T);
    auto downV   = solve(S0, r, vDown, T);
    auto upR     = solve(S0, r + dr, v0, T);
    auto downR   = solve(S0, r - dr, v0, T);
    bool hasTomorrow = T > oneDay;
    std::future<double> tomorrow;
    if (hasTomorrow) tomorrow = solve(S0, r, v0, T - oneDay);

    RiskMetrics greeks;
    double basePrice = base.get();
    double priceUpS = upS.get(), priceDownS = downS.get();
    greeks.Delta = (priceUpS - priceDownS) / (2.0 * dS);
    greeks.Gamma = (priceUpS - 2.0 * basePrice + priceDownS) / (dS * dS);

    greeks.Vega = (upV.get() - downV.get()) / (v0 + dv - vDown);

    // Theta is (Price Tomorrow - Price Today) / 1 Day, expressed per year
    greeks.Theta = hasTomorrow ? (tomorrow.get() - basePrice) / oneDay : 0.0;

    greeks.Rho = (upR.get() - downR.get()) / (2.0 * dr);

    return greeks;
}
