#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <string>
#include <map>
#include <chrono>
#include <algorithm>
#include <memory>
#include <cmath>
#include "PayOff.h"
#include "HestonMonteCarlo.h"
#include "HestonFDM.h"
#include "Greeks.h"
#include "BlackScholes.h"
#include "BinomialTree.h"

// ---------------------------------------------------------------------------
// Usage
//   ./pricer
//       Classic mode: reads heston_params.txt, prices a 30-day ATM American put
//       and prints the dashboard.
//
//   ./pricer --json [--params FILE] [--type call|put] [--strike K]
//                   [--days D | --T YEARS] [--S0 S] [--r R]
//                   [--kappa K --theta T --sigma S --rho R --v0 V]
//                   [--mc-paths N] [--mc-steps N] [--tree-steps N]
//                   [--ns N] [--nv N] [--nt N] [--smax-mult M] [--vmax V]
//                   [--no-greeks]
//       Machine mode (used by the Streamlit front end): every input can be
//       given on the command line (values override the params file) and the
//       results are printed as a single JSON object.
// ---------------------------------------------------------------------------

namespace {

using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Smallest number of time steps that keeps the explicit Heston scheme stable:
// the diagonal coefficient 1 - dt*(v S^2/dS^2 + sigma^2 v/dv^2 + r) must stay
// non-negative at the worst grid node (S = Smax, v = vmax). 10% safety margin.
int stableTimeSteps(double T, double sigma, double r, int Ns, int Nv, double vmax) {
    double sRatio = Ns - 1.0;                 // Smax / dS
    double dv = vmax / (Nv - 1.0);
    double rate = vmax * sRatio * sRatio + sigma * sigma * vmax / (dv * dv) + std::fabs(r);
    return static_cast<int>(std::ceil(1.1 * T * rate));
}

std::string jnum(double x) {
    if (!std::isfinite(x)) return "null";
    std::ostringstream os;
    os << std::setprecision(12) << x;
    return os.str();
}

} // namespace

int main(int argc, char* argv[]) {
    // --- 1. Parse command line -------------------------------------------
    std::map<std::string, std::string> opt;
    bool jsonMode = false, withGreeks = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") { jsonMode = true; continue; }
        if (a == "--no-greeks") { withGreeks = false; continue; }
        if (a.rfind("--", 0) == 0 && i + 1 < argc) { opt[a.substr(2)] = argv[++i]; continue; }
        std::cerr << "Unrecognised argument: " << a << std::endl;
        return 2;
    }
    auto has = [&](const char* k) { return opt.count(k) > 0; };
    auto num = [&](const char* k, double def) { return has(k) ? std::stod(opt[k]) : def; };

    // --- 2. Load calibrated parameters (file, then CLI overrides) ---------
    double kappa = 0, theta = 0, sigma = 0, rho = 0, v0 = 0, S0 = 0, r = 0;
    const char* keys[] = {"kappa", "theta", "sigma", "rho", "v0", "S0", "r"};
    bool allOnCli = std::all_of(std::begin(keys), std::end(keys), [&](const char* k) { return has(k); });
    if (!allOnCli) {
        std::string path = has("params") ? opt["params"] : "heston_params.txt";
        std::ifstream paramFile(path);
        if (!paramFile.is_open()) {
            std::cerr << "ERROR: Run python calibrate_heston.py first!" << std::endl;
            return 1;
        }
        paramFile >> kappa >> theta >> sigma >> rho >> v0 >> S0 >> r;
    }
    try {
        kappa = num("kappa", kappa); theta = num("theta", theta); sigma = num("sigma", sigma);
        rho = num("rho", rho); v0 = num("v0", v0); S0 = num("S0", S0); r = num("r", r);
    } catch (const std::exception&) {
        std::cerr << "ERROR: a numeric argument could not be parsed." << std::endl;
        return 2;
    }

    // --- 3. Contract & numerical configuration ---------------------------
    double K, T, smaxMult, vmax;
    int mcSteps, mcPaths, treeSteps, Ns, Nv, NtRequested;
    std::string type;
    try {
        type = has("type") ? opt["type"] : "put";
        K = num("strike", S0);                       // At-The-Money by default
        T = has("T") ? num("T", 0) : num("days", 30.0) / 365.0;
        mcSteps = (int)num("mc-steps", 30);
        mcPaths = (int)num("mc-paths", 100000);
        treeSteps = (int)num("tree-steps", 1000);
        Ns = (int)num("ns", 100);                    // Stock price nodes
        Nv = (int)num("nv", 50);                     // Variance nodes
        NtRequested = (int)num("nt", 5000);          // Time steps (raised if unstable)
        smaxMult = num("smax-mult", 2.0);            // Grid goes up to M * max(S0, K)
        vmax = num("vmax", 1.0);                     // Grid goes up to 100% variance
    } catch (const std::exception&) {
        std::cerr << "ERROR: a numeric argument could not be parsed." << std::endl;
        return 2;
    }
    if (type != "call" && type != "put") { std::cerr << "ERROR: --type must be call or put" << std::endl; return 2; }
    if (S0 <= 0 || K <= 0 || T <= 0 || v0 < 0 || sigma <= 0 || std::fabs(rho) >= 1.0 ||
        mcSteps < 1 || mcPaths < 2 || treeSteps < 1 || Ns < 3 || Nv < 3 || NtRequested < 1 || smaxMult <= 1.0) {
        std::cerr << "ERROR: invalid model, contract or grid parameters." << std::endl;
        return 2;
    }
    vmax = std::max(vmax, 1.5 * (v0 + 0.01));    // keep v0 (and the vega bump) inside the grid
    double Smax = smaxMult * std::max(S0, K);
    int Nt = std::max(NtRequested, stableTimeSteps(T, sigma, r + 0.01, Ns, Nv, vmax));

    std::unique_ptr<PayOff> payoff;
    if (type == "call") payoff.reset(new PayOffCall(K));
    else payoff.reset(new PayOffPut(K));
    const PayOff& thePayOff = *payoff;

    if (!jsonMode) {
        std::cout << "--- Heston Parameters Loaded ---" << std::endl;
        std::cout << "Spot Price : $" << S0 << std::endl;
        std::cout << "Risk-Free  : " << r * 100 << "%" << std::endl;
        std::cout << "\nCalculating Prices across all Models..." << std::endl;
    }

    // --- 4. Price across all models ---------------------------------------
    // Calculate Volatility for BSM/Binomial (Roughly sqrt of variance)
    double vol = std::sqrt(v0);
    Clock::time_point t0;

    t0 = Clock::now();
    double bsmPrice = (type == "call") ? bs_call_price(S0, K, r, vol, T) : bs_put_price(S0, K, r, vol, T);
    double bsmMs = msSince(t0);

    t0 = Clock::now();
    double treePrice = SimpleBinomialTree(S0, thePayOff, r, vol, T, treeSteps);
    double treeMs = msSince(t0);

    t0 = Clock::now();
    double treeAmPrice = AmericanBinomialTree(S0, thePayOff, r, vol, T, treeSteps);
    double treeAmMs = msSince(t0);

    double mcStdErr = 0.0;
    t0 = Clock::now();
    double mcPrice = HestonMonteCarlo(S0, thePayOff, r, v0, kappa, theta, sigma, rho, T, mcSteps, mcPaths, &mcStdErr);
    double mcMs = msSince(t0);

    t0 = Clock::now();
    double fdmPrice = HestonFDM_Explicit(S0, thePayOff, r, v0, kappa, theta, sigma, rho, T, Ns, Nv, Nt, Smax, vmax);
    double fdmMs = msSince(t0);

    if (!jsonMode) {
        std::cout << "\n=========================================" << std::endl;
        std::cout << "         PRICING ENGINE DASHBOARD        " << std::endl;
        std::cout << "=========================================" << std::endl;
        std::cout << "1. Black-Scholes (Analytical)  : $" << bsmPrice << std::endl;
        std::cout << "2. Binomial Tree (" << treeSteps << " Steps)  : $" << treePrice << std::endl;
        std::cout << "3. Heston Monte Carlo (" << mcPaths / 1000 << "k)   : $" << mcPrice << std::endl;
        std::cout << "4. Heston FDM (American PDE)   : $" << fdmPrice << std::endl;
        std::cout << "=========================================" << std::endl;
    }

    // --- 5. Risk management (the Greeks) ----------------------------------
    RiskMetrics risk{0, 0, 0, 0, 0};
    double greeksMs = 0.0;
    if (withGreeks) {
        if (!jsonMode)
            std::cout << "\nCalculating Risk Profile (Greeks) via Finite Difference Bumping..." << std::endl;
        t0 = Clock::now();
        risk = CalculateHestonGreeks(S0, thePayOff, r, v0, kappa, theta, sigma, rho, T, Ns, Nv, Nt, Smax, vmax);
        greeksMs = msSince(t0);
    }

    if (!jsonMode) {
        if (withGreeks) {
            std::cout << "\n--- OPTION RISK PROFILE ---" << std::endl;
            std::cout << "Delta : " << risk.Delta << " (Directional Risk)" << std::endl;
            std::cout << "Gamma : " << risk.Gamma << " (Convexity Risk)" << std::endl;
            std::cout << "Vega  : " << risk.Vega  << " (Volatility Risk)" << std::endl;
            std::cout << "Theta : " << risk.Theta << " (Time Decay per year)" << std::endl;
            std::cout << "Rho   : " << risk.Rho   << " (Interest Rate Risk)" << std::endl;
        }
        return 0;
    }

    // --- 6. JSON output ----------------------------------------------------
    std::ostringstream js;
    js << "{\n"
       << "  \"inputs\": {\"type\": \"" << type << "\", \"S0\": " << jnum(S0) << ", \"K\": " << jnum(K)
       << ", \"T\": " << jnum(T) << ", \"r\": " << jnum(r) << ", \"kappa\": " << jnum(kappa)
       << ", \"theta\": " << jnum(theta) << ", \"sigma\": " << jnum(sigma) << ", \"rho\": " << jnum(rho)
       << ", \"v0\": " << jnum(v0) << "},\n"
       << "  \"config\": {\"mc_paths\": " << mcPaths << ", \"mc_steps\": " << mcSteps
       << ", \"tree_steps\": " << treeSteps << ", \"ns\": " << Ns << ", \"nv\": " << Nv
       << ", \"nt_requested\": " << NtRequested << ", \"nt\": " << Nt
       << ", \"smax\": " << jnum(Smax) << ", \"vmax\": " << jnum(vmax) << "},\n"
       << "  \"prices\": {\n"
       << "    \"bsm\": {\"price\": " << jnum(bsmPrice) << ", \"ms\": " << jnum(bsmMs) << "},\n"
       << "    \"binomial_european\": {\"price\": " << jnum(treePrice) << ", \"ms\": " << jnum(treeMs) << "},\n"
       << "    \"binomial_american\": {\"price\": " << jnum(treeAmPrice) << ", \"ms\": " << jnum(treeAmMs) << "},\n"
       << "    \"heston_mc\": {\"price\": " << jnum(mcPrice) << ", \"std_error\": " << jnum(mcStdErr)
       << ", \"ms\": " << jnum(mcMs) << "},\n"
       << "    \"heston_fdm\": {\"price\": " << jnum(fdmPrice) << ", \"ms\": " << jnum(fdmMs) << "}\n"
       << "  },\n"
       << "  \"greeks\": ";
    if (withGreeks) {
        js << "{\"Delta\": " << jnum(risk.Delta) << ", \"Gamma\": " << jnum(risk.Gamma)
           << ", \"Vega\": " << jnum(risk.Vega) << ", \"Theta\": " << jnum(risk.Theta)
           << ", \"Rho\": " << jnum(risk.Rho) << ", \"ms\": " << jnum(greeksMs) << "}\n";
    } else {
        js << "null\n";
    }
    js << "}\n";
    std::cout << js.str();
    return 0;
}
