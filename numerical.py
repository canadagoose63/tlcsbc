# Monte Carlo for b*(theta) with audit noise and implementable payout p(hat G, hat theta)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse

# ---------- Model primitives ----------

def hazard(theta):
    """IFR prior: Weibull(k=2, scale=1) -> h(theta)=2*theta."""
    return 2.0 * theta

def bstar(theta, lambda_T, gamma, omega_b, alpha, kappa, bbar):
    """Closed-form optimal cap under quadratic rescue cost."""
    val = ((gamma * omega_b / lambda_T) * hazard(theta) - alpha) / kappa
    return np.clip(val, 0.0, bbar)

def beta_threshold(Ghat, bbar, tau):
    """
    Threshold rule for beta(Ghat): piecewise constant.
    By default we take beta in {0, bbar} with cutoff tau.
    """
    return np.where(Ghat >= tau, bbar, 0.0)

def thresholds(lambda_T, gamma, omega_b, alpha, kappa, bbar):
    """Closed-form cutoffs for b*(theta)."""
    thetamin = alpha / (2.0 * (gamma * omega_b / lambda_T))
    thetadag = (kappa * bbar + alpha) / (2.0 * (gamma * omega_b / lambda_T))
    return thetamin, thetadag

def fixed_point_lambda(theta_draws, omega_T, omega_b, m, gamma, alpha, kappa, bbar,
                       tol=1e-10, maxit=200):
    """
    Solve lambda_T = omega_T - omega_b * m * P(0 < b*(theta) < bbar)
    by simple fixed-point iteration.
    """
    lam = omega_T
    for _ in range(maxit):
        b = bstar(theta_draws, lam, gamma, omega_b, alpha, kappa, bbar)
        pin = np.mean((b > 0.0) & (b < bbar))
        new_lam = omega_T - omega_b * m * pin
        if abs(new_lam - lam) < tol:
            lam = new_lam
            break
        lam = new_lam
    return lam, pin

# ---------- Implementable payout simulation ----------

def simulate(theta, lambda_T, params, noise_sigma=0.0, beta_tau=None, rng=None):
    """
    Simulate implementable payout given draws of theta.

    Args:
      theta: array of types
      lambda_T: scalar discretion/commitment weight
      params: dict with keys gamma, omega_b, omega_T, alpha, kappa, bbar
      noise_sigma: std dev of audit noise N(0, sigma^2); 0 => no noise
      beta_tau: cutoff for threshold beta(Ghat); default = 0.25 * bbar (can change)
      rng: numpy Generator

    Returns:
      dict with arrays: b_star, Ghat, betaG, payout, and binding indicators.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    gamma, omega_b, alpha, kappa, bbar = (
        params["gamma"], params["omega_b"], params["alpha"], params["kappa"], params["bbar"]
    )
    # Optimal caps
    b_star = bstar(theta, lambda_T, gamma, omega_b, alpha, kappa, bbar)

    # Audit noise and observed need (you can replace the measurement model as needed)
    eta = rng.normal(0.0, noise_sigma, size=theta.size) if noise_sigma > 0 else 0.0
    G_true = theta  # simplest mapping for illustration
    Ghat = np.maximum(0.0, G_true + eta)  # observed audited measure

    # Threshold beta(Ghat)
    if beta_tau is None:
        beta_tau = 0.25 * bbar  # a small positive cutoff; adjust as needed
    betaG = beta_threshold(Ghat, bbar, beta_tau)

    # Implementable payout: indicator for Ghat>0 is already built into min by the 0 floor
    # Explicitly include it for clarity
    payout_raw = np.minimum.reduce([betaG, b_star, Ghat])
    payout = np.where(Ghat > 0.0, payout_raw, 0.0)

    # Binding indicators (which element is the min)
    bind_beta = (betaG <= b_star) & (betaG <= Ghat) & (betaG > 0.0)
    bind_bthr = (b_star <= betaG) & (b_star <= Ghat) & (b_star > 0.0)
    bind_Ghat = (Ghat  <= betaG) & (Ghat  <= b_star) & (Ghat  > 0.0)
    zero_gate = (payout == 0.0)

    return dict(
        b_star=b_star, Ghat=Ghat, betaG=betaG, payout=payout,
        bind_beta=bind_beta, bind_bthr=bind_bthr, bind_Ghat=bind_Ghat, zero_gate=zero_gate
    )

# ---------- Plot helpers (one chart per figure; default colors only) ----------

def plot_bstar(grid, b_commit_th, b_disc_th, centers, mc_commit_mean, mc_disc_mean,
               vlines, outfile):
    plt.figure(figsize=(8,5))
    plt.plot(grid, b_commit_th, label="b*(θ) — commitment")
    plt.plot(grid, b_disc_th, linestyle="--", label="b*(θ) — discretion")
    plt.scatter(centers, mc_commit_mean, s=12, label="MC mean — commitment")
    plt.scatter(centers, mc_disc_mean, s=12, marker="x", label="MC mean — discretion")
    for x in vlines:
        plt.axvline(x, linestyle=":")
    plt.title("Monte Carlo vs. closed-form: b*(θ) under quadratic rescue cost")
    plt.xlabel("θ (fiscal-need type)")
    plt.ylabel("b*(θ)")
    plt.grid(True, which="both", linestyle=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=180)
    plt.close()

def plot_payout_vs_theta(theta, payout, label, outfile, nbins=60):
    # bin by theta, show mean payout per bin
    bins = np.linspace(0.0, np.quantile(theta, 0.995), nbins)
    digitized = np.digitize(theta, bins)
    centers = 0.5 * (bins[1:] + bins[:-1])
    means = np.array([payout[digitized == i+1].mean() if np.any(digitized == i+1) else np.nan
                      for i in range(len(centers))])
    plt.figure(figsize=(8,5))
    plt.scatter(centers, means, s=12, label=label)
    plt.title("Implementable payout (binned mean) vs. θ")
    plt.xlabel("θ (fiscal-need type)")
    plt.ylabel("p(Ĝ, θ)")
    plt.grid(True, which="both", linestyle=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=180)
    plt.close()

# ---------- Main ----------

def main():
    ap = argparse.ArgumentParser()
    # Sample + noise
    ap.add_argument("--N", type=int, default=200_000, help="MC sample size")
    ap.add_argument("--seed", type=int, default=42, help="random seed")
    ap.add_argument("--noise_sigma", type=float, default=0.10, help="audit noise std dev (0 => no noise)")
    # Policy/tech parameters
    ap.add_argument("--m", type=float, default=0.5, help="slope of interior segment in t=2 rule (0<m<1)")
    ap.add_argument("--omega_T", type=float, default=1.0)
    ap.add_argument("--omega_b", type=float, default=0.8)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--bbar", type=float, default=0.8)
    # beta(Ghat) threshold
    ap.add_argument("--beta_tau", type=float, default=None, help="cutoff τ for beta(Ĝ); default=0.25*bbar")
    # Outputs
    ap.add_argument("--out_png_bstar", default="MC_bstar_plot.png")
    ap.add_argument("--out_png_pay_commit", default="MC_payout_theta_commit.png")
    ap.add_argument("--out_png_pay_discretion", default="MC_payout_theta_discretion.png")
    ap.add_argument("--out_csv", default="MC_bstar_summary.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    # Draw theta ~ Weibull(k=2, scale=1)
    theta = rng.weibull(a=2.0, size=args.N)

    params = dict(
        gamma=args.gamma, omega_b=args.omega_b, omega_T=args.omega_T,
        alpha=args.alpha, kappa=args.kappa, bbar=args.bbar
    )

    # Commitment
    lambda_commit = args.omega_T
    sim_c = simulate(theta, lambda_commit, params,
                     noise_sigma=args.noise_sigma, beta_tau=args.beta_tau, rng=rng)

    # Discretion: lambda_T fixed point
    lambda_disc, pin_disc = fixed_point_lambda(
        theta, args.omega_T, args.omega_b, args.m, args.gamma, args.alpha, args.kappa, args.bbar
    )
    sim_d = simulate(theta, lambda_disc, params,
                     noise_sigma=args.noise_sigma, beta_tau=args.beta_tau, rng=rng)

    # Closed-form b*(theta) curves for plotting
    grid = np.linspace(0.0, np.quantile(theta, 0.995), 400)
    b_commit_th = bstar(grid, lambda_commit, args.gamma, args.omega_b, args.alpha, args.kappa, args.bbar)
    b_disc_th   = bstar(grid, lambda_disc,   args.gamma, args.omega_b, args.alpha, args.kappa, args.bbar)

    # MC binned means for b*(theta)
    bins = np.linspace(0.0, np.quantile(theta, 0.995), 60)
    digitized = np.digitize(theta, bins)
    centers = 0.5 * (bins[1:] + bins[:-1])
    def bin_mean(x):
        out = np.empty(len(centers)); out[:] = np.nan
        for i in range(len(centers)):
            mask = (digitized == i+1)
            out[i] = x[mask].mean() if np.any(mask) else np.nan
        return out
    mc_commit_mean = bin_mean(sim_c["b_star"])
    mc_disc_mean   = bin_mean(sim_d["b_star"])

    # Threshold lines
    th_min_c, th_dag_c = thresholds(lambda_commit, args.gamma, args.omega_b, args.alpha, args.kappa, args.bbar)
    th_min_d, th_dag_d = thresholds(lambda_disc,   args.gamma, args.omega_b, args.alpha, args.kappa, args.bbar)

    # ---- Figures ----
    plot_bstar(
        grid, b_commit_th, b_disc_th, centers, mc_commit_mean, mc_disc_mean,
        vlines=(th_min_c, th_dag_c, th_min_d, th_dag_d),
        outfile=args.out_png_bstar
    )
    plot_payout_vs_theta(theta, sim_c["payout"], "p(Ĝ,θ) — commitment", args.out_png_pay_commit)
    plot_payout_vs_theta(theta, sim_d["payout"], "p(Ĝ,θ) — discretion", args.out_png_pay_discretion)

    # ---- Shares of binding constraints ----
    def shares(sim):
        n = sim["payout"].size
        return dict(
            share_beta = sim["bind_beta"].mean(),
            share_bthr = sim["bind_bthr"].mean(),
            share_Ghat = sim["bind_Ghat"].mean(),
            share_zero = sim["zero_gate"].mean()
        )

    shares_c = shares(sim_c)
    shares_d = shares(sim_d)

    # ---- Thresholds (MC) ----
    eps = 1e-6
    def sim_thresholds(thetas, bvals, bbar):
        idx = np.argsort(thetas)
        ths = thetas[idx]; bs = bvals[idx]
        pos = np.argmax(bs > eps)
        cap = np.argmax(bs >= (bbar - eps))
        theta_min_hat = ths[pos] if (bs > eps).any() else np.nan
        theta_dag_hat = ths[cap] if (bs >= (bbar - eps)).any() else np.nan
        return theta_min_hat, theta_dag_hat

    th_min_hat_c, th_dag_hat_c = sim_thresholds(theta, sim_c["b_star"], args.bbar)
    th_min_hat_d, th_dag_hat_d = sim_thresholds(theta, sim_d["b_star"], args.bbar)

    # ---- Summary CSV ----
    summary = pd.DataFrame({
        "Regime": ["Commitment", "Discretion"],
        "lambda_T (theory/fixed point)": [lambda_commit, lambda_disc],
        "theta_min (theory)":            [th_min_c, th_min_d],
        "theta_min (MC)":                [th_min_hat_c, th_min_hat_d],
        "theta_dagger (theory)":         [th_dag_c, th_dag_d],
        "theta_dagger (MC)":             [th_dag_hat_c, th_dag_hat_d],
        "P(0<b*<bbar) (fixed-point)":    [np.mean((sim_c["b_star"]>0)&(sim_c["b_star"]<args.bbar)), 
                                          np.mean((sim_d["b_star"]>0)&(sim_d["b_star"]<args.bbar))],
        "Mean payout p(Ĝ,θ)":            [sim_c["payout"].mean(), sim_d["payout"].mean()],
        "Share binding beta(Ghat)":      [shares_c["share_beta"], shares_d["share_beta"]],
        "Share binding b*(theta)":       [shares_c["share_bthr"], shares_d["share_bthr"]],
        "Share binding Ghat":            [shares_c["share_Ghat"], shares_d["share_Ghat"]],
        "Share zero payout":             [shares_c["share_zero"], shares_d["share_zero"]],
    })
    summary.to_csv(args.out_csv, index=False)

    # ---- Console report ----
    print("\n=== Parameters ===")
    print(f"N={args.N}, noise_sigma={args.noise_sigma}, m={args.m}, beta_tau={args.beta_tau or 0.25*args.bbar}")
    print(f"(omega_T, omega_b, gamma, alpha, kappa, bbar) = "
          f"({args.omega_T}, {args.omega_b}, {args.gamma}, {args.alpha}, {args.kappa}, {args.bbar})")

    print("\n=== Discretion fixed point ===")
    print(f"lambda_T ≈ {lambda_disc:.6f}")

    print("\n=== Thresholds (theory vs MC) ===")
    print(summary[[
        "Regime", "lambda_T (theory/fixed point)",
        "theta_min (theory)","theta_min (MC)",
        "theta_dagger (theory)","theta_dagger (MC)"
    ]].to_string(index=False))

    print("\n=== Binding shares and mean payouts (MC) ===")
    print(summary[[
        "Regime", "Mean payout p(Ĝ,θ)",
        "Share zero payout", "Share binding beta(Ghat)", 
        "Share binding b*(theta)", "Share binding Ghat"
    ]].to_string(index=False))

    print(f"\nSaved plots:\n  {args.out_png_bstar}\n  {args.out_png_pay_commit}\n  {args.out_png_pay_discretion}")
    print(f"Saved CSV:\n  {args.out_csv}\n")

if __name__ == "__main__":
    main()

"""
Usage examples:
  python mc_bstar_noise_payout.py
  python mc_bstar_noise_payout.py --noise_sigma 0.2 --m 0.6 --beta_tau 0.15
  python mc_bstar_noise_payout.py --N 500000 --seed 123
Notes:
  - Set --noise_sigma 0 to turn off audit noise.
  - beta(Ĝ) is a simple threshold rule beta ∈ {0, bbar} with cutoff τ; adjust --beta_tau if desired.
  - The mapping G_true = theta is a minimal illustration; replace it with your preferred production/audit mapping if needed.
"""