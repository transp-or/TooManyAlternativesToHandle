#!/usr/bin/env python3
"""Generate appendix parameter-recovery tables at the shared stopping rule."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parent
SOURCE = RESULTS / "all_estimators_95ci_metrics_stopping_criterion.csv"
OUTPUT = RESULTS / "parameter_recovery_stopping_criterion_appendix_tables.tex"

PARAMETERS = [
    "beta_cost", "beta_rating", "beta_log_dist", "beta_chinese",
    "beta_french", "beta_indian", "beta_japanese", "beta_korean",
    "beta_lebanese", "beta_mexican",
]
PARAMETER_LABELS = {
    "beta_cost": r"$\theta_{\mathrm{cost}}$",
    "beta_rating": r"$\theta_{\mathrm{rating}}$",
    "beta_log_dist": r"$\theta_{\log(\mathrm{d})}$",
    "beta_chinese": r"$\theta_{\mathrm{Chinese}}$",
    "beta_french": r"$\theta_{\mathrm{French}}$",
    "beta_indian": r"$\theta_{\mathrm{Indian}}$",
    "beta_japanese": r"$\theta_{\mathrm{Japanese}}$",
    "beta_korean": r"$\theta_{\mathrm{Korean}}$",
    "beta_lebanese": r"$\theta_{\mathrm{Lebanese}}$",
    "beta_mexican": r"$\theta_{\mathrm{Mexican}}$",
}
MCMC_ESTIMATORS = ["BI", "AdaptiveSampler", "TURBOLFI"]


def fmt(value: float, digits: int = 3) -> str:
    """Format finite numbers with significant digits in compact LaTeX form."""
    if pd.isna(value):
        return "--"
    value = float(value)
    if value == 0:
        return f"{value:.{digits - 1}f}"
    exponent = int(np.floor(np.log10(abs(value))))
    if -3 <= exponent < 4:
        decimals = max(digits - exponent - 1, 0)
        return f"{value:.{decimals}f}"
    mantissa = f"{value:.{digits - 1}e}"
    return mantissa.replace("e+0", "e").replace("e+", "e").replace("e-0", "e-")


def t_score(row: pd.Series) -> float:
    return (row["posterior_mean"] - row["true_value"]) / row["posterior_sd"]


def mcmc_cells(row: pd.Series) -> list[str]:
    return [
        fmt(row["posterior_mean"]),
        fmt(row["posterior_sd"]),
        fmt(row["r_hat"]),
        fmt(row["ess_bulk"]),
        fmt(row["ess_tail"]),
        fmt(t_score(row)),
    ]


def mle_cells(row: pd.Series) -> list[str]:
    return [
        fmt(row["posterior_mean"]),
        fmt(row["posterior_sd"]),
        fmt(t_score(row)),
    ]


def table_for_j(frame: pd.DataFrame, j: int) -> str:
    rows: list[str] = []
    for n in (10_000, 20_000, 50_000):
        config = frame[(frame["J"] == j) & (frame["N"] == n) & (frame["P"] == 10)]
        for index, parameter in enumerate(PARAMETERS):
            subset = config[config["parameter"] == parameter].set_index("estimator")
            required = set(MCMC_ESTIMATORS + ["MLE"])
            missing = required - set(subset.index)
            if missing:
                raise ValueError(f"J={j}, N={n}, {parameter}: missing {sorted(missing)}")

            config_cell = (
                rf"\multirow{{10}}{{*}}{{\makecell{{$J={j}$\\$N={n}$}}}}"
                if index == 0 else ""
            )
            values = [
                config_cell,
                PARAMETER_LABELS[parameter],
                fmt(subset.loc["BI", "true_value"]),
                *mcmc_cells(subset.loc["BI"]),
                *mcmc_cells(subset.loc["AdaptiveSampler"]),
                *mcmc_cells(subset.loc["TURBOLFI"]),
                *mle_cells(subset.loc["MLE"]),
            ]
            rows.append(" & ".join(values) + r" \\")
        if n != 50_000:
            rows.append(r"\midrule")

    caption = (
        "Detailed parameter-recovery and convergence results at the shared "
        rf"stopping criterion for $J={j}$."
    )
    label = f"tab:parameter_recovery_j{j}_stopping"
    return "\n".join([
        r"\clearpage",
        r"\newgeometry{top=1cm,bottom=1.5cm,left=2.5cm,right=2.5cm}",
        r"\begin{landscape}",
        r"\thispagestyle{plain}",
        r"\begin{table}[p]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.1pt}",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\begin{tabular}{llr|rrrrrr|rrrrrr|rrrrrr|rrr}",
        r"\toprule",
        r"\multirow{2}{*}{Config.} & \multirow{2}{*}{Parameter} & \multirow{2}{*}{True} & \multicolumn{6}{c}{BI (Full)} & \multicolumn{6}{c}{Adaptive Sampling} & \multicolumn{6}{c}{TuRBOLFI} & \multicolumn{3}{c}{MLE--SA (additional)} \\",
        r"\cmidrule(lr){4-9}\cmidrule(lr){10-15}\cmidrule(lr){16-21}\cmidrule(lr){22-24}",
        r" & & & \makecell{Post.\\mean} & \makecell{Post.\\SD} & \makecell{$\hat R$} & \makecell{ESS\\bulk} & \makecell{ESS\\tail} & \makecell{$t$\\score} & \makecell{Post.\\mean} & \makecell{Post.\\SD} & \makecell{$\hat R$} & \makecell{ESS\\bulk} & \makecell{ESS\\tail} & \makecell{$t$\\score} & \makecell{Post.\\mean} & \makecell{Post.\\SD} & \makecell{$\hat R$} & \makecell{ESS\\bulk} & \makecell{ESS\\tail} & \makecell{$t$\\score} & \makecell{Est.\\mean} & \makecell{Est.\\SD} & \makecell{$t$\\score} \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\end{landscape}",
        r"\restoregeometry",
    ])


def main() -> None:
    frame = pd.read_csv(SOURCE)
    if frame.duplicated(["J", "N", "P", "parameter", "estimator"]).any():
        raise ValueError("Source has duplicate configuration/parameter/estimator rows")
    expected = {(j, n) for j in (100, 200, 500) for n in (10_000, 20_000, 50_000)}
    observed = set(frame.loc[frame["P"] == 10, ["J", "N"]].itertuples(index=False, name=None))
    if observed != expected:
        raise ValueError(f"Unexpected configuration inventory: {sorted(observed)}")

    header = "\n".join([
        "% Generated from results/all_estimators_95ci_metrics_stopping_criterion.csv.",
        "% Requires geometry, pdflscape, booktabs, multirow, and makecell in the preamble.",
        "% t scores are recomputed from unrounded CSV values: (posterior_mean - true_value) / posterior_sd.",
    ])
    OUTPUT.write_text(header + "\n\n" + "\n\n".join(table_for_j(frame, j) for j in (100, 200, 500)) + "\n")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
