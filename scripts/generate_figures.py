"""Gera as figuras usadas no README a partir de Base_RH.xlsx.

Uso:
    python scripts/generate_figures.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import turnover_viz as tv

OUTPUT = tv.ROOT / "assets" / "figures"

FIGURES = {
    "01-panorama.png": tv.kpi_banner,
    "02-fatores-de-risco.png": tv.risk_factors,
    "03-hora-extra-x-salario.png": tv.overtime_salary_heatmap,
    "04-tempo-de-empresa.png": tv.tenure_curve,
    "05-forca-de-associacao.png": tv.association_ranking,
}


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
