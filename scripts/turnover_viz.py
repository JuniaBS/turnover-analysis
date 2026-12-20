"""Dados, métricas e identidade visual da análise de turnover.

Este módulo concentra tudo que é compartilhado entre o notebook e o script
``generate_figures.py``: leitura da base, criação das faixas, cálculo das taxas
com intervalo de confiança e as funções de gráfico no padrão visual do projeto.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Base_RH.xlsx"
TARGET = "Funcionário_deixou_a_empresa"

# ---------------------------------------------------------------------------
# Identidade visual
# ---------------------------------------------------------------------------
# Uma cor de destaque (risco) + cinza neutro. A cor só aparece onde há algo a
# dizer: grupos com taxa acima da média geral.
ACCENT = "#C2410C"        # destaque: acima da média
ACCENT_SOFT = "#FDBA74"
NEUTRAL = "#CBD5E1"       # demais grupos
INK = "#0F172A"           # títulos e valores
TEXT = "#334155"          # texto corrido
MUTED = "#64748B"         # rótulos secundários, linha de referência
GRID = "#E2E8F0"
BG = "#FFFFFF"
PANEL = "#F8FAFC"

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "turnover", ["#FFF7ED", "#FDBA74", "#EA580C", "#7C2D12"]
)

SOURCE_NOTE = "Fonte: Base_RH.xlsx (dados fictícios, n = 1.470) · Barras de erro: IC 95% (Wilson)"


FONT_CANDIDATES = ["Segoe UI", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"]


def _available_fonts() -> list[str]:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return [name for name in FONT_CANDIDATES if name in installed] or ["DejaVu Sans"]


def apply_style() -> None:
    """Aplica o tema padrão do projeto ao Matplotlib."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "font.family": _available_fonts(),
            "font.size": 11,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": False,
            "xtick.color": MUTED,
            "ytick.color": TEXT,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
        }
    )


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
AGE_LABELS = ["18–25", "26–35", "36–45", "46–55", "56+"]
SALARY_LABELS = ["Até 2,5 mil", "2,5–5 mil", "5–7,5 mil", "7,5–10 mil", "Acima de 10 mil"]
TENURE_LABELS = ["0–1 ano", "2–3 anos", "4–5 anos", "6–10 anos", "Mais de 10 anos"]

ORDERS = {
    "Faz_hora_extras?": ["Sim", "Não"],
    "Equilibrio_de_Vida": ["Ruim", "Bom", "Muito bom", "Excelente"],
    "E-Sat": ["Baixo", "Médio", "Alto", "Muito Alto"],
    "Faixa_Salarial": SALARY_LABELS,
    "Faixa_Etaria": AGE_LABELS,
    "Faixa_Tempo_Empresa": TENURE_LABELS,
    "Estado_Civil": ["Solteiro", "Casado", "Divorciado"],
    "Frequência de Viagens": ["Viaja frequentemente", "Viaja raramente", "Não viaja"],
}


def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Lê a aba ``Base`` e cria a variável-alvo e as faixas analíticas."""
    df = pd.read_excel(path, sheet_name="Base", header=6).dropna(how="all")
    df["Saiu"] = df[TARGET].eq("Sim")
    df["Faixa_Etaria"] = pd.cut(df["Idade"], [17, 25, 35, 45, 55, np.inf], labels=AGE_LABELS)
    df["Faixa_Salarial"] = pd.cut(
        df["Salário"], [0, 2500, 5000, 7500, 10000, np.inf], labels=SALARY_LABELS, include_lowest=True
    )
    df["Faixa_Tempo_Empresa"] = pd.cut(
        df["Tempo_de_empresa"], [-1, 1, 3, 5, 10, np.inf], labels=TENURE_LABELS
    )
    return df


def wilson_interval(successes: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Intervalo de confiança de Wilson para proporções (robusto para n pequeno)."""
    successes = np.asarray(successes, dtype=float)
    n = np.asarray(n, dtype=float)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def turnover_rate(df: pd.DataFrame, column: str, order: list[str] | None = None) -> pd.DataFrame:
    """Taxa de turnover por grupo, com n, desligamentos e IC 95% (em %)."""
    grouped = df.groupby(column, observed=True)["Saiu"].agg(saidas="sum", n="size")
    order = order or ORDERS.get(column)
    if order:
        grouped = grouped.reindex([o for o in order if o in grouped.index])
    low, high = wilson_interval(grouped["saidas"], grouped["n"])
    grouped["taxa"] = grouped["saidas"] / grouped["n"] * 100
    grouped["ic_inf"] = low * 100
    grouped["ic_sup"] = high * 100
    return grouped


FRIENDLY_NAMES = {
    "Faz_hora_extras?": "Hora extra",
    "Faixa_Tempo_Empresa": "Tempo de empresa",
    "Faixa_Salarial": "Faixa salarial",
    "Qte_ações_da_empresa": "Ações da empresa",
    "Faixa_Etaria": "Faixa etária",
    "Estado_Civil": "Estado civil",
    "Frequência de Viagens": "Frequência de viagens",
    "E-Sat": "Satisfação (E-Sat)",
    "Equilibrio_de_Vida": "Equilíbrio vida–trabalho",
    "Formação": "Formação",
    "Gênero": "Gênero",
}


def association_table(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Teste qui-quadrado de independência e V de Cramér de cada variável com o turnover."""
    rows = []
    for col in columns or list(FRIENDLY_NAMES):
        table = pd.crosstab(df[col], df["Saiu"])
        chi2, p_value, dof, _ = chi2_contingency(table)
        cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
        rows.append({"variavel": FRIENDLY_NAMES.get(col, col), "coluna": col, "qui2": chi2,
                     "gl": dof, "p_valor": p_value, "v_cramer": cramers_v})
    return pd.DataFrame(rows).sort_values("v_cramer", ascending=False).reset_index(drop=True)


def pct(value: float, decimals: int = 1) -> str:
    """Formata percentual no padrão brasileiro (vírgula decimal)."""
    return f"{value:.{decimals}f}%".replace(".", ",")


def thousands(value: int) -> str:
    return f"{value:,}".replace(",", ".")


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
def rate_bars(ax, rates: pd.DataFrame, overall: float, title: str, xmax: float | None = None) -> None:
    """Barras horizontais de turnover por grupo, com IC 95% e linha da média geral."""
    labels = [str(i) for i in rates.index]
    y = np.arange(len(rates))[::-1]
    colors = [ACCENT if v > overall else NEUTRAL for v in rates["taxa"]]
    xmax = xmax or max(rates["ic_sup"].max() * 1.12, overall * 1.6)

    ax.barh(y, rates["taxa"], color=colors, height=0.62, zorder=2)
    ax.errorbar(
        rates["taxa"], y,
        xerr=[rates["taxa"] - rates["ic_inf"], rates["ic_sup"] - rates["taxa"]],
        fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5, alpha=0.45, zorder=3,
    )
    ax.axvline(overall, color=MUTED, linestyle=(0, (5, 3)), linewidth=1.2, zorder=4)

    for yi, (_, row) in zip(y, rates.iterrows()):
        ax.annotate(
            pct(row["taxa"]), (row["ic_sup"], yi), xytext=(5, 0), textcoords="offset points",
            va="center", ha="left", fontsize=10.5, fontweight="bold", color=INK,
        )
        ax.annotate(
            f"n={thousands(int(row['n']))}", (row["ic_sup"], yi), xytext=(48, 0), textcoords="offset points",
            va="center", ha="left", fontsize=9, color=MUTED,
        )

    ax.set_yticks(y, labels)
    ax.set_xlim(0, xmax * 1.45)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title(title)


def figure_header(fig, title: str, subtitle: str, note: str = SOURCE_NOTE, top: float = 0.97) -> None:
    height = fig.get_figheight()
    fig.text(0.03, top, title, fontsize=20, fontweight="bold", color=INK, va="top")
    fig.text(0.03, top - 0.42 / height, subtitle, fontsize=12, color=MUTED, va="top")
    if note:
        fig.text(0.03, 0.015, note, fontsize=9, color=MUTED, va="bottom")


def kpi_banner(df: pd.DataFrame):
    """Painel de indicadores (capa do README)."""
    total = len(df)
    leavers = int(df["Saiu"].sum())
    overall = leavers / total * 100
    ot = turnover_rate(df, "Faz_hora_extras?")
    ratio = ot.loc["Sim", "taxa"] / ot.loc["Não", "taxa"]
    tenure = turnover_rate(df, "Faixa_Tempo_Empresa")

    tiles = [
        (thousands(total), "colaboradores\nanalisados", INK),
        (thousands(leavers), "desligamentos\nno período", INK),
        (pct(overall), "taxa geral\nde turnover", ACCENT),
        (f"{ratio:.1f}x".replace(".", ","), "mais saídas entre quem\nfaz hora extra", ACCENT),
        (pct(tenure.iloc[0]["taxa"], 0), "de turnover entre quem\ntem até 1 ano de casa", ACCENT),
    ]

    fig = plt.figure(figsize=(14, 3.0), dpi=200)
    fig.text(0.03, 0.93, "Análise de Turnover · Panorama", fontsize=18, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.79, "Quem sai, quanto sai e onde o risco se concentra", fontsize=11.5, color=MUTED, va="top")

    n = len(tiles)
    gap, left, width = 0.015, 0.03, 0.94
    tile_w = (width - gap * (n - 1)) / n
    for i, (value, label, color) in enumerate(tiles):
        x0 = left + i * (tile_w + gap)
        box = FancyBboxPatch(
            (x0, 0.04), tile_w, 0.58, boxstyle="round,pad=0,rounding_size=0.025",
            transform=fig.transFigure, facecolor=PANEL, edgecolor=GRID, linewidth=1,
        )
        fig.add_artist(box)
        fig.text(x0 + 0.018, 0.45, value, fontsize=27, fontweight="bold", color=color, va="center")
        fig.text(x0 + 0.018, 0.19, label, fontsize=10, color=TEXT, va="center", linespacing=1.3)
    return fig


def risk_factors(df: pd.DataFrame):
    """Small multiples: turnover por fator, com a média geral como referência."""
    overall = df["Saiu"].mean() * 100
    panels = [
        ("Faz_hora_extras?", "Faz hora extra?"),
        ("Equilibrio_de_Vida", "Equilíbrio vida–trabalho"),
        ("E-Sat", "Satisfação com o clima (E-Sat)"),
        ("Faixa_Salarial", "Faixa salarial mensal"),
        ("Faixa_Etaria", "Faixa etária"),
        ("Estado_Civil", "Estado civil"),
    ]
    rates = {col: turnover_rate(df, col) for col, _ in panels}
    xmax = max(r["ic_sup"].max() for r in rates.values()) * 1.05

    fig, axes = plt.subplots(
        2, 3, figsize=(16, 9), dpi=200,
        gridspec_kw={"height_ratios": [4, 5], "hspace": 0.45, "wspace": 0.55},
    )
    for ax, (col, title) in zip(axes.flat, panels):
        rate_bars(ax, rates[col], overall, title, xmax=xmax)

    fig.subplots_adjust(top=0.8, bottom=0.08, left=0.1, right=0.97)
    figure_header(
        fig,
        "Onde o turnover se concentra",
        f"Taxa de desligamento por grupo. Em laranja, grupos acima da média geral (linha tracejada, {pct(overall)}).",
    )
    return fig


def overtime_salary_heatmap(df: pd.DataFrame):
    """Mapa de calor: hora extra × faixa salarial."""
    table = df.pivot_table(
        index="Faz_hora_extras?", columns="Faixa_Salarial", values="Saiu",
        aggfunc=["mean", "size"], observed=False,
    )
    rate = table["mean"].reindex(index=["Sim", "Não"], columns=SALARY_LABELS) * 100
    size = table["size"].reindex(index=["Sim", "Não"], columns=SALARY_LABELS)

    fig, ax = plt.subplots(figsize=(13, 4.8), dpi=200)
    ax.imshow(rate.values, cmap=HEATMAP_CMAP, vmin=0, vmax=70, aspect="auto")
    for (i, j), value in np.ndenumerate(rate.values):
        color = BG if value >= 35 else INK
        ax.text(j, i - 0.08, pct(value), ha="center", va="center", fontsize=15, fontweight="bold", color=color)
        ax.text(j, i + 0.22, f"n={int(size.values[i, j])}", ha="center", va="center", fontsize=9.5, color=color, alpha=0.85)

    ax.set_xticks(range(len(SALARY_LABELS)), SALARY_LABELS)
    ax.set_yticks([0, 1], ["Faz hora extra", "Não faz hora extra"])
    ax.tick_params(axis="x", labeltop=True, labelbottom=False, pad=8)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(SALARY_LABELS)), minor=True)
    ax.set_yticks([-0.5, 0.5, 1.5], minor=True)
    ax.grid(which="minor", color=BG, linewidth=4)
    ax.tick_params(which="minor", length=0)

    fig.subplots_adjust(top=0.7, bottom=0.1, left=0.15, right=0.97)
    figure_header(
        fig,
        "Hora extra + salário baixo: a combinação de maior risco",
        "Taxa de turnover em cada combinação de hora extra e faixa salarial mensal",
        note="Fonte: Base_RH.xlsx (dados fictícios, n = 1.470)",
    )
    return fig


def tenure_curve(df: pd.DataFrame):
    """Turnover por tempo de empresa."""
    overall = df["Saiu"].mean() * 100
    rates = turnover_rate(df, "Faixa_Tempo_Empresa")

    fig, ax = plt.subplots(figsize=(13, 5.6), dpi=200)
    x = np.arange(len(rates))
    colors = [ACCENT if v > overall else NEUTRAL for v in rates["taxa"]]
    ax.bar(x, rates["taxa"], color=colors, width=0.62, zorder=2)
    ax.errorbar(
        x, rates["taxa"],
        yerr=[rates["taxa"] - rates["ic_inf"], rates["ic_sup"] - rates["taxa"]],
        fmt="none", ecolor=INK, elinewidth=0.9, capsize=3, alpha=0.45, zorder=3,
    )
    ax.axhline(overall, color=MUTED, linestyle=(0, (5, 3)), linewidth=1.2, zorder=4)
    ax.text(len(rates) - 0.5, overall + 0.8, f"média geral {pct(overall)}", ha="right", va="bottom", fontsize=9.5, color=MUTED)

    for xi, (_, row) in zip(x, rates.iterrows()):
        ax.text(xi, row["ic_sup"] + 1.2, pct(row["taxa"]), ha="center", va="bottom", fontsize=12, fontweight="bold", color=INK)

    ax.set_xticks(x, [f"{label}\nn={thousands(int(n))}" for label, n in zip(rates.index.astype(str), rates["n"])])
    ax.tick_params(axis="x", pad=8, labelsize=11, labelcolor=TEXT)
    ax.set_yticks([])
    ax.set_ylim(0, rates["ic_sup"].max() * 1.2)
    ax.spines["bottom"].set_color(GRID)

    fig.subplots_adjust(top=0.8, bottom=0.17, left=0.03, right=0.97)
    figure_header(
        fig,
        "O risco é maior nos primeiros anos de casa",
        "Taxa de turnover por tempo de empresa: o primeiro ano concentra a maior taxa de saída",
    )
    return fig


def association_ranking(df: pd.DataFrame):
    """Ranking de força de associação (V de Cramér) entre cada variável e o turnover."""
    table = association_table(df).iloc[::-1]
    significant = table["p_valor"] < 0.05
    y = np.arange(len(table))

    fig, ax = plt.subplots(figsize=(13, 6.4), dpi=200)
    ax.barh(y, table["v_cramer"], color=np.where(significant, ACCENT, NEUTRAL), height=0.62, zorder=2)
    for yi, (_, row) in zip(y, table.iterrows()):
        p_text = "p < 0,001" if row["p_valor"] < 0.001 else f"p = {row['p_valor']:.2f}".replace(".", ",")
        ax.annotate(f"{row['v_cramer']:.2f}".replace(".", ","), (row["v_cramer"], yi), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=10.5, fontweight="bold", color=INK)
        ax.annotate(p_text, (row["v_cramer"], yi), xytext=(40, 0), textcoords="offset points",
                    va="center", fontsize=9, color=MUTED)

    ax.set_yticks(y, table["variavel"])
    ax.set_xticks([])
    ax.set_xlim(0, table["v_cramer"].max() * 1.35)
    ax.spines["bottom"].set_visible(False)

    fig.subplots_adjust(top=0.8, bottom=0.08, left=0.2, right=0.97)
    figure_header(
        fig,
        "Quais variáveis mais se associam ao turnover?",
        "Força da associação (V de Cramér, teste qui-quadrado). Em cinza, associações não significativas (p ≥ 0,05).",
        note="Fonte: Base_RH.xlsx (dados fictícios, n = 1.470) · V de Cramér: 0 = sem associação, 1 = associação perfeita",
    )
    return fig
