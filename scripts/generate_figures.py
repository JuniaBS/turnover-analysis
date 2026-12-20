"""Gera as figuras usadas no README a partir de Base_RH.xlsx.

Uso:
    python scripts/generate_figures.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import turnover_model as tm
import turnover_viz as tv

OUTPUT = tv.ROOT / "assets" / "figures"

FIGURES = {
    "01-panorama.png": tv.kpi_banner,
    "02-fatores-de-risco.png": tv.risk_factors,
    "03-hora-extra-x-salario.png": tv.overtime_salary_heatmap,
    "04-tempo-de-empresa.png": tv.tenure_curve,
    "05-forca-de-associacao.png": tv.association_ranking,
}


def odds_ratios(df):
    return tm.odds_ratio_plot(tm.odds_ratio_table(tm.fit_logit(tm.build_features(df))))


def model_performance(df):
    X_train, X_test, y_train, y_test = tm.split(tm.build_features(df))
    model = tm.candidate_models()["Regressão logística"]
    return tm.model_performance_plot(tm.evaluate_holdout(model, X_train, X_test, y_train, y_test))


FIGURES["06-odds-ratios.png"] = odds_ratios
FIGURES["07-modelo-preditivo.png"] = model_performance


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tv.apply_style()
    df = tv.load_data()
    for filename, build in FIGURES.items():
        fig = build(df)
        fig.savefig(OUTPUT / filename, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
        print(f"ok  {OUTPUT.relative_to(tv.ROOT) / filename}")


if __name__ == "__main__":
    main()
