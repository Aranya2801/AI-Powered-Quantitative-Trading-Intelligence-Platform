"""Study 2: does portfolio optimisation beat 1/N on a universe of tech stocks?

    python scripts/run_portfolio_study.py
    python scripts/run_portfolio_study.py --quick

Needs results/tables/regime_probabilities.csv.gz from run_regime_study.py
for the regime overlay part.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantai.backtest import annual_turnover, run_portfolio, run_timing, wealth  # noqa: E402
from quantai.data import cash_rate_for, close_panel, load_market, load_stocks, simple_returns  # noqa: E402
from quantai.features import momentum_12_1  # noqa: E402
from quantai.metrics import holm, sharpe_ci, sharpe_difference, summary  # noqa: E402
from quantai.portfolio import ALLOCATORS, risk_contributions, shrunk_cov  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})

PERIODS = [("2008-01-01", "2012-12-31"), ("2013-01-01", "2019-12-31"), ("2020-01-01", "2026-12-31")]


def make_extra_inputs(mom: pd.DataFrame):
    def extra(date, names):
        return {"momentum": mom.loc[date, names]}
    return extra


def run_all(rets, mom, pc, cost_bps=None, lookback=None, names=None, end=None):
    out = {}
    for name, fn in ALLOCATORS.items():
        if names and name not in names:
            continue
        out[name] = run_portfolio(
            rets,
            fn,
            start=pc["test_start"],
            end=end,
            lookback=lookback or pc["lookback"],
            cost_bps=pc["cost_bps"] if cost_bps is None else cost_bps,
            allocator_kwargs={"cap": pc["cap"], "risk_aversion": pc["risk_aversion"]},
            extra_inputs=make_extra_inputs(mom) if name == "black_litterman" else None,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    pc = cfg["portfolio"]
    n_boot = 300 if args.quick else 2000
    # --quick writes to results/quick/ so it never overwrites a full run
    out = Path(cfg["results_dir"]) / ("quick" if args.quick else "")
    tables, figs = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    stocks = load_stocks(cfg["data_dir"], cfg["tickers"])
    closes = close_panel(stocks)
    rets = simple_returns(closes).loc["1995":]
    # keep the calendar where most names trade; drops a handful of odd dates
    rets = rets[rets.notna().sum(axis=1) >= 5]
    mom = momentum_12_1(closes).reindex(rets.index)
    market = load_market(cfg["data_dir"])
    rf = cash_rate_for(rets.index, market)

    # ---- main run --------------------------------------------------------
    results = run_all(rets, mom, pc)
    rows = {}
    for name, res in results.items():
        s = summary(res.returns, rf)
        s["turnover_per_year"] = annual_turnover(res.turnover, len(res.returns))
        s["avg_names"] = res.n_assets.mean()
        w = res.weights
        s["effective_n"] = (1 / (w**2).sum(axis=1)).mean()
        s["max_weight"] = w.max(axis=1).mean()
        s["sharpe_gross"] = summary(res.gross, rf)["sharpe"]
        rows[name] = s
    table = pd.DataFrame(rows).T

    ew_ex = results["equal_weight"].returns - rf.reindex(results["equal_weight"].returns.index)
    for name, res in results.items():
        ex = res.returns - rf.reindex(res.returns.index)
        table.loc[name, "sharpe_lo"], table.loc[name, "sharpe_hi"] = sharpe_ci(ex, n_boot=n_boot)
        if name != "equal_weight":
            d = sharpe_difference(ex, ew_ex, n_boot=n_boot)
            table.loc[name, "diff_vs_ew"] = d["diff"]
            table.loc[name, "p_vs_ew"] = d["p"]
    table["p_holm"] = holm(table["p_vs_ew"])
    cols = ["cagr", "vol", "sharpe", "sharpe_lo", "sharpe_hi", "sharpe_gross", "diff_vs_ew", "p_vs_ew", "p_holm",
            "max_dd", "calmar", "cvar_5", "turnover_per_year", "effective_n", "max_weight", "avg_names"]
    table = table[cols].astype(float)
    table.to_csv(tables / "portfolio_main.csv", float_format="%.4f")
    print(table.round(3).to_string())

    # ---- sub-periods -------------------------------------------------------
    sub = {}
    for a, b in PERIODS:
        sub[f"{a[:4]}-{b[2:4]}"] = {n: summary(r.returns.loc[a:b], rf)["sharpe"] for n, r in results.items()}
    sub = pd.DataFrame(sub)
    sub.to_csv(tables / "portfolio_subperiods.csv", float_format="%.3f")
    print(sub.round(2).to_string())

    # ---- sensitivity: costs and lookback -------------------------------------
    sens = []
    for c in [0, 10, 25, 50]:
        for name, res in (results.items() if c == pc["cost_bps"] else run_all(rets, mom, pc, cost_bps=c).items()):
            sr = summary(res.returns, rf)["sharpe"]
            sens.append({"knob": "cost_bps", "value": c, "allocator": name, "sharpe": sr})
    for lb in [126, 504]:
        for name, res in run_all(rets, mom, pc, lookback=lb).items():
            sr = summary(res.returns, rf)["sharpe"]
            sens.append({"knob": "lookback", "value": lb, "allocator": name, "sharpe": sr})
    for name, res in results.items():
        sens.append({"knob": "lookback", "value": pc["lookback"], "allocator": name,
                     "sharpe": summary(res.returns, rf)["sharpe"]})
    sens = pd.DataFrame(sens).pivot_table(index="allocator", columns=["knob", "value"], values="sharpe")
    sens.to_csv(tables / "portfolio_sensitivity.csv", float_format="%.3f")
    print(sens.round(2).to_string())

    # ---- leave-one-stock-out: how much does the ranking depend on one name? ----
    if not args.quick:
        loo = []
        for t in rets.columns:
            sub_rets = rets.drop(columns=[t])
            res = run_all(sub_rets, mom.drop(columns=[t]), pc, names=["equal_weight", "mean_variance", "min_variance"])
            row = {"dropped": t}
            row.update({n: summary(r.returns, rf)["sharpe"] for n, r in res.items()})
            loo.append(row)
        loo = pd.DataFrame(loo).set_index("dropped")
        loo["mv_minus_ew"] = loo["mean_variance"] - loo["equal_weight"]
        loo.sort_values("mv_minus_ew").to_csv(tables / "portfolio_leave_one_out.csv", float_format="%.4f")
        print(loo.sort_values("mv_minus_ew").round(3).head(5).to_string())

    # ---- regime overlay ----------------------------------------------------
    probs_path = tables / "regime_probabilities.csv.gz"
    overlay_rows = []
    if probs_path.exists():
        probs = pd.read_csv(probs_path, index_col=0, parse_dates=True)
        expo = 1 - probs["s3_p2"]  # 3-state model, out of the stressed state
        end = probs.index[-1]
        for name in ["equal_weight", "min_variance", "risk_parity", "hrp"]:
            book = results[name].returns.loc[:end]
            r_rf = rf.reindex(book.index)
            base = summary(book, r_rf)
            ov = run_timing(expo, book, r_rf, cost_bps=2.0)
            s = summary(ov["ret"], ov["rf"])
            overlay_rows.append({
                "book": name, "sharpe": base["sharpe"], "max_dd": base["max_dd"], "cagr": base["cagr"],
                "sharpe_overlay": s["sharpe"], "max_dd_overlay": s["max_dd"], "cagr_overlay": s["cagr"],
                "avg_exposure": ov["exposure"].mean(),
            })
        overlay = pd.DataFrame(overlay_rows).set_index("book")
        overlay.to_csv(tables / "portfolio_regime_overlay.csv", float_format="%.4f")
        print(overlay.round(3).to_string())

    # ---- figures ----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for name, res in results.items():
        w = wealth(res.returns)
        ax.semilogy(w.index, w, lw=1.0, label=f"{name} (SR {table.loc[name, 'sharpe']:.2f})")
    ax.set_ylabel("growth of $1 (log scale), after 10 bp costs")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "portfolio_equity_curves.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name in table.index:
        ax.scatter(table.loc[name, "vol"], table.loc[name, "cagr"], s=30)
        ax.annotate(name, (table.loc[name, "vol"], table.loc[name, "cagr"]), fontsize=8,
                    xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("annualised volatility")
    ax.set_ylabel("CAGR")
    fig.tight_layout()
    fig.savefig(figs / "portfolio_risk_return.png")
    plt.close(fig)

    # weights through time for three allocators
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, name in zip(axes, ["min_variance", "risk_parity", "hrp"]):
        w = results[name].weights
        w = w.reindex(columns=rets.columns, fill_value=0.0)
        colours = plt.cm.tab20(np.linspace(0, 1, w.shape[1]))
        ax.stackplot(w.index, w.T.to_numpy(), labels=w.columns, colors=colours, lw=0)
        ax.set_title(name)
        ax.set_ylim(0, 1)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "portfolio_weights.png")
    plt.close(fig)

    # how concentrated is risk in the 1/N book on the last rebalance?
    last = results["equal_weight"].weights.index[-1]
    i = rets.index.get_loc(last)
    names = list(results["equal_weight"].weights.columns[results["equal_weight"].weights.loc[last] > 0])
    window = rets.iloc[i - pc["lookback"] + 1 : i + 1][names]
    cov = shrunk_cov(window)
    rc = pd.DataFrame({n: risk_contributions(results[n].weights.loc[last, names], cov)
                       for n in ["equal_weight", "risk_parity", "hrp", "min_variance"]})
    rc.to_csv(tables / "portfolio_risk_contributions_latest.csv", float_format="%.4f")
    eig = np.linalg.eigvalsh(np.corrcoef(window.to_numpy().T))[::-1]
    print(f"first eigenvalue of the correlation matrix explains {eig[0] / eig.sum():.0%} of variance ({last.date()})")


if __name__ == "__main__":
    main()
