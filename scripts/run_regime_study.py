"""Study 1: can a regime model time the US equity market?

    python scripts/run_regime_study.py            # full run, ~3 min
    python scripts/run_regime_study.py --quick    # fewer restarts and bootstrap draws

Writes results/tables/regime_*.csv and results/figures/regime_*.png.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantai.backtest import run_timing, wealth  # noqa: E402
from quantai.data import load_market, load_vix  # noqa: E402
from quantai.features import above_moving_average, realised_vol  # noqa: E402
from quantai.metrics import holm, sharpe_ci, sharpe_difference, summary  # noqa: E402
from quantai.regimes import filtered_probabilities, fit_hmm, smoothed_probabilities, walk_forward_regimes  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


def observations(market, vix, start, end):
    obs = pd.DataFrame({"ret": np.log1p(market["mkt"]), "log_vix": np.log(vix)}).dropna()
    return obs.loc[start:end]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    rc = cfg["regime"]
    n_init = 2 if args.quick else rc["n_init"]
    n_boot = 300 if args.quick else 2000
    # --quick writes to results/quick/ so it never overwrites a full run
    out = Path(cfg["results_dir"]) / ("quick" if args.quick else "")
    tables, figs = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    market = load_market(cfg["data_dir"])
    vix = load_vix(cfg["data_dir"])
    obs = observations(market, vix, rc["start"], rc["end"])
    test = obs.index[obs.index >= rc["test_start"]]
    r = market["mkt"].reindex(test)
    rf = market["rf"].reindex(test)
    print(f"observations {obs.index[0].date()} -> {obs.index[-1].date()}, test from {test[0].date()}")

    # ---- regime probabilities -------------------------------------------
    p2, log2 = walk_forward_regimes(obs, rc["test_start"], n_states=2, n_init=n_init)
    p3, log3 = walk_forward_regimes(obs, rc["test_start"], n_states=3, n_init=n_init)
    pd.DataFrame(log2).to_csv(tables / "regime_refits_2state.csv", index=False, float_format="%.6g")
    pd.DataFrame(log3).to_csv(tables / "regime_refits_3state.csv", index=False, float_format="%.6g")

    # full-sample fits, to measure the two kinds of look-ahead
    full = fit_hmm(obs.to_numpy(), n_states=2, n_init=n_init)
    X = obs.to_numpy()
    p_full_filt = pd.Series(filtered_probabilities(full, X)[:, 0], index=obs.index)
    p_full_smooth = pd.Series(smoothed_probabilities(full, X)[:, 0], index=obs.index)

    # ---- exposures ---------------------------------------------------------
    price = market["close"]
    vol21 = realised_vol(market["mkt"], 21)
    vt = (rc["vol_target"] / vol21).clip(upper=rc["max_leverage"])
    exposures = {
        "buy_and_hold": pd.Series(1.0, index=test),
        "vol_target": vt,
        "vol_target_no_leverage": vt.clip(upper=1.0),
        "trend_200d": above_moving_average(price, 200),
        "hmm2_calm": p2["p0"],
        "hmm3_not_stressed": 1 - p3["p2"],
        "hmm3_x_vol_target": (1 - p3["p2"]) * vt,
    }
    avg_hmm2 = p2["p0"].reindex(test).mean()
    exposures["static_mix_same_exposure"] = pd.Series(avg_hmm2, index=test)

    lookahead = {
        "walk_forward + filter (tradeable)": p2["p0"],
        "full-sample fit + filter": p_full_filt,
        "full-sample fit + smoothing": p_full_smooth,
    }

    rows, curves = [], {}
    for name, e in exposures.items():
        res = run_timing(e.reindex(test), r, rf, rc["cost_bps"])
        s = summary(res["ret"], res["rf"])
        s["avg_exposure"] = res["exposure"].mean()
        s["turnover_per_year"] = res["turnover"].sum() / s["years"]
        s["name"] = name
        rows.append(s)
        curves[name] = res
    table = pd.DataFrame(rows).set_index("name")

    # inference against buy-and-hold
    bh_ex = curves["buy_and_hold"]["ret"] - curves["buy_and_hold"]["rf"]
    for name, res in curves.items():
        ex = res["ret"] - res["rf"]
        lo, hi = sharpe_ci(ex, n_boot=n_boot)
        table.loc[name, "sharpe_lo"], table.loc[name, "sharpe_hi"] = lo, hi
        if name != "buy_and_hold":
            d = sharpe_difference(ex, bh_ex, n_boot=n_boot)
            table.loc[name, "diff_vs_bh"] = d["diff"]
            table.loc[name, "p_vs_bh"] = d["p"]
    table["p_holm"] = holm(table["p_vs_bh"])

    cols = ["cagr", "vol", "sharpe", "sharpe_lo", "sharpe_hi", "diff_vs_bh", "p_vs_bh", "p_holm",
            "sortino", "max_dd", "calmar", "avg_exposure", "turnover_per_year"]
    table[cols].to_csv(tables / "regime_timing.csv", float_format="%.4f")
    print(table[cols].round(3).to_string())

    # look-ahead decomposition
    la_rows = []
    tradeable = p2["p0"].reindex(test) > 0.5
    for name, p in lookahead.items():
        res = run_timing(p.reindex(test), r, rf, rc["cost_bps"])
        s = summary(res["ret"], res["rf"])
        la_rows.append({"version": name, "sharpe": s["sharpe"], "cagr": s["cagr"], "max_dd": s["max_dd"],
                        "switches_per_year": ((p.reindex(test) > 0.5).astype(int).diff().abs().sum()) / s["years"],
                        "days_disagreeing_with_tradeable": ((p.reindex(test) > 0.5) != tradeable).mean()})
        curves["LA: " + name] = res
    la = pd.DataFrame(la_rows).set_index("version")
    la.to_csv(tables / "regime_lookahead.csv", float_format="%.4f")
    print(la.round(3).to_string())

    # EM finds local optima; check how much the 3-state result moves with the seed
    if not args.quick:
        seed_rows = []
        for seed in [0, 100, 200, 300]:
            p, _ = walk_forward_regimes(obs, rc["test_start"], n_states=3, n_init=n_init, seed=seed)
            res = run_timing((1 - p["p2"]).reindex(test), r, rf, rc["cost_bps"])
            s = summary(res["ret"], res["rf"])
            seed_rows.append({"seed": seed, "sharpe": s["sharpe"], "max_dd": s["max_dd"],
                              "avg_exposure": res["exposure"].mean()})
        pd.DataFrame(seed_rows).to_csv(tables / "regime_seed_robustness.csv", index=False, float_format="%.4f")
        print(pd.DataFrame(seed_rows).round(3).to_string(index=False))

    # what the regimes look like: return and volatility by (filtered) state, next-day
    state = (p2["p0"] < 0.5).astype(int).reindex(test)
    nxt = r.shift(-1)
    by_state = pd.DataFrame({
        "share_of_days": state.value_counts(normalize=True).sort_index(),
        "next_day_mean_ann": nxt.groupby(state).mean() * 252,
        "next_day_vol_ann": nxt.groupby(state).std() * np.sqrt(252),
    })
    by_state["next_day_sharpe"] = (nxt - rf.shift(-1)).groupby(state).mean() / nxt.groupby(state).std() * np.sqrt(252)
    by_state.index = ["calm", "stressed"]
    by_state.to_csv(tables / "regime_state_stats.csv", float_format="%.4f")
    print(by_state.round(3).to_string())

    # ---- figures -------------------------------------------------------------
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    lvl = price.reindex(test)
    ax[0].semilogy(lvl.index, lvl, color="k", lw=0.8)
    stressed = (p2["p0"].reindex(test) < 0.5)
    ax[0].fill_between(lvl.index, lvl.min(), lvl.max(), where=stressed, color="tab:red", alpha=0.15, lw=0,
                       label="filtered P(stressed) > 0.5")
    ax[0].set_ylabel("S&P 500 (log scale)")
    ax[0].legend(loc="upper left", frameon=False)
    ax[1].plot(test, 1 - p_full_smooth.reindex(test), color="tab:orange", lw=1.6, alpha=0.8,
               label="full sample, smoothed (look-ahead)")
    ax[1].plot(p2.index, 1 - p2["p0"], color="k", lw=0.5, label="walk-forward, filtered")
    ax[1].set_ylabel("P(stressed)")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(figs / "regime_probabilities.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    show = ["buy_and_hold", "vol_target", "trend_200d", "hmm2_calm", "hmm3_not_stressed",
            "static_mix_same_exposure"]
    for name in show:
        w = wealth(curves[name]["ret"])
        ax.semilogy(w.index, w, lw=1.0, label=f"{name} (SR {table.loc[name, 'sharpe']:.2f})")
    ax.set_ylabel("growth of $1 (log scale)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "regime_equity_curves.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.barh(range(len(la)), la["sharpe"], color=["tab:green", "tab:orange", "tab:red"])
    ax.set_yticks(range(len(la)))
    ax.set_yticklabels(la.index)
    ax.axvline(table.loc["buy_and_hold", "sharpe"], color="k", ls="--", lw=0.8, label="buy and hold")
    ax.set_xlabel("Sharpe ratio, 1997-2025, after costs")
    ax.legend(frameon=False, loc="lower right")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(figs / "regime_lookahead.png")
    plt.close(fig)

    # latest filtered state, used by the API
    latest = {
        "date": str(p2.index[-1].date()),
        "p_calm_2state": float(p2["p0"].iloc[-1]),
        "p_stressed_3state": float(p3["p2"].iloc[-1]),
    }
    (out / "latest_regime.json").write_text(json.dumps(latest, indent=2))
    p2.join(p3.add_prefix("s3_")).to_csv(tables / "regime_probabilities.csv.gz", float_format="%.5f")


if __name__ == "__main__":
    main()
