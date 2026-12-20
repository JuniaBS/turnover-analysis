"""Modelagem do turnover: regressão logística explicativa e modelo preditivo de risco.

- ``fit_logit``: regressão logística (statsmodels) para estimar o efeito de cada
  fator controlando pelos demais, em forma de *odds ratios*.
- ``compare_models`` / ``evaluate_holdout``: comparação de algoritmos por
  validação cruzada e avaliação final em uma base de teste separada.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

import turnover_viz as tv

RANDOM_STATE = 42
PROTECTIVE = "#0F766E"  # fatores associados a MENOR chance de saída

# Nome da variável no modelo -> (rótulo legível, unidade do efeito)
FEATURES = {
    "hora_extra": ("Faz hora extra", "sim vs. não"),
    "equilibrio_ruim": ("Equilíbrio vida–trabalho ruim", "sim vs. não"),
    "esat_baixo": ("Satisfação (E-Sat) baixa", "sim vs. não"),
    "sem_acoes": ("Não possui ações da empresa", "sim vs. não"),
    "viaja_freq": ("Viaja frequentemente", "sim vs. não"),
    "solteiro": ("Solteiro(a)", "sim vs. não"),
    "genero_h": ("Gênero H", "H vs. M"),
    "n_empresas": ("Empresas em que já trabalhou", "+1 empresa"),
    "anos_sem_promocao": ("Anos desde a última promoção", "+1 ano"),
    "distancia_km": ("Distância do trabalho", "+1 km"),
    "salario_mil": ("Salário mensal", "+R$ 1 mil"),
    "tempo_empresa": ("Tempo de empresa", "+1 ano"),
    "idade": ("Idade", "+1 ano"),
    "horas_treinamento": ("Horas de treinamento", "+1 hora"),
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transforma a base em variáveis numéricas para modelagem (alvo: ``saiu``)."""
    return pd.DataFrame(
        {
            "saiu": df["Saiu"].astype(int),
            "hora_extra": df["Faz_hora_extras?"].eq("Sim").astype(int),
            "equilibrio_ruim": df["Equilibrio_de_Vida"].eq("Ruim").astype(int),
            "esat_baixo": df["E-Sat"].eq("Baixo").astype(int),
            "sem_acoes": df["Qte_ações_da_empresa"].eq(0).astype(int),
            "viaja_freq": df["Frequência de Viagens"].eq("Viaja frequentemente").astype(int),
            "solteiro": df["Estado_Civil"].eq("Solteiro").astype(int),
            "genero_h": df["Gênero"].eq("H").astype(int),
            "n_empresas": df["Qte_Empresas_Trabalhadas"],
            "anos_sem_promocao": df["Anos_desde_a_ultima_promocao"],
            "distancia_km": df["Distância_do_trabalho"],
            "salario_mil": df["Salário"] / 1000,
            "tempo_empresa": df["Tempo_de_empresa"],
            "idade": df["Idade"],
            "horas_treinamento": df["Horas_de_treinamento"],
        },
        index=df.index,
    )


# ---------------------------------------------------------------------------
# 1. Regressão logística explicativa
# ---------------------------------------------------------------------------
def fit_logit(features: pd.DataFrame):
    """Ajusta a regressão logística com todas as variáveis de ``FEATURES``."""
    formula = "saiu ~ " + " + ".join(FEATURES)
    return smf.logit(formula, data=features).fit(disp=0)


def odds_ratio_table(result) -> pd.DataFrame:
    """Odds ratios com IC 95% e p-valor, em ordem de efeito."""
    ci = np.exp(result.conf_int())
    table = pd.DataFrame(
        {
            "variavel": [FEATURES[v][0] for v in FEATURES],
            "efeito_de": [FEATURES[v][1] for v in FEATURES],
            "odds_ratio": np.exp(result.params[list(FEATURES)]).values,
            "ic_inf": ci.loc[list(FEATURES), 0].values,
            "ic_sup": ci.loc[list(FEATURES), 1].values,
            "p_valor": result.pvalues[list(FEATURES)].values,
        },
        index=list(FEATURES),
    )
    return table.sort_values("odds_ratio", ascending=False)


def odds_ratio_plot(table: pd.DataFrame):
    """Forest plot dos odds ratios (escala log), com 1 = sem efeito."""
    table = table.iloc[::-1]
    y = np.arange(len(table))
    significant = table["p_valor"] < 0.05
    colors = np.where(~significant, tv.NEUTRAL, np.where(table["odds_ratio"] > 1, tv.ACCENT, PROTECTIVE))

    fig, ax = plt.subplots(figsize=(13, 7.6), dpi=200)
    ax.axvline(1, color=tv.MUTED, linestyle=(0, (5, 3)), linewidth=1.2, zorder=1)
    ax.hlines(y, table["ic_inf"], table["ic_sup"], color=colors, linewidth=2.4, zorder=2)
    ax.scatter(table["odds_ratio"], y, s=70, color=colors, zorder=3, edgecolor=tv.BG, linewidth=1.5)

    for yi, (_, row) in zip(y, table.iterrows()):
        label = f"{row['odds_ratio']:.2f}".replace(".", ",") + "x"
        if row["ic_sup"] < 1:  # efeito protetor: rótulo à esquerda, longe da linha de 1x
            ax.annotate(label, (row["ic_inf"], yi), xytext=(-8, 0), textcoords="offset points",
                        va="center", ha="right", fontsize=10.5, fontweight="bold", color=tv.INK)
        else:
            ax.annotate(label, (max(row["ic_sup"], 1.0), yi), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=10.5, fontweight="bold", color=tv.INK)

    ax.set_xscale("log")
    ticks = [0.5, 0.75, 1, 1.5, 2, 3, 5, 8]
    ax.set_xticks(ticks, [f"{t:g}".replace(".", ",") + "x" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.6, 10)
    ax.set_yticks(y, [f"{row['variavel']}  ({row['efeito_de']})" for _, row in table.iterrows()])
    ax.tick_params(axis="y", labelsize=10.5)
    ax.spines["bottom"].set_color(tv.GRID)
    ax.text(1.03, len(table) - 0.3, "aumenta a chance de saída →", color=tv.ACCENT, fontsize=10, va="bottom")
    ax.text(0.97, len(table) - 0.3, "← reduz", color=PROTECTIVE, fontsize=10, va="bottom", ha="right")

    fig.subplots_adjust(top=0.8, bottom=0.1, left=0.32, right=0.97)
    tv.figure_header(
        fig,
        "Efeito de cada fator, controlando pelos demais",
        "Odds ratios da regressão logística com IC 95%. Em cinza, efeitos não significativos (p ≥ 0,05).",
        note="Fonte: Base_RH.xlsx (dados fictícios, n = 1.470) · Escala logarítmica · 1x = sem efeito",
    )
    return fig


# ---------------------------------------------------------------------------
# 2. Modelo preditivo
# ---------------------------------------------------------------------------
def candidate_models() -> dict[str, Pipeline]:
    return {
        "Regressão logística": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        ),
        "Random Forest": make_pipeline(
            RandomForestClassifier(n_estimators=400, min_samples_leaf=5, random_state=RANDOM_STATE)
        ),
        "Gradient Boosting": make_pipeline(
            HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE)
        ),
    }


def split(features: pd.DataFrame, test_size: float = 0.25):
    X = features.drop(columns="saiu")
    y = features["saiu"]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def compare_models(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Validação cruzada estratificada (5 folds) apenas na base de treino."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in candidate_models().items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_validate(model, X_train, y_train, cv=cv, scoring=["roc_auc", "average_precision"])
        rows.append({
            "modelo": name,
            "auc_roc_media": scores["test_roc_auc"].mean(),
            "auc_roc_dp": scores["test_roc_auc"].std(),
            "auc_pr_media": scores["test_average_precision"].mean(),
        })
    return pd.DataFrame(rows).sort_values("auc_roc_media", ascending=False).reset_index(drop=True)


@dataclass
class HoldoutResult:
    model: Pipeline
    y_test: pd.Series
    proba: np.ndarray
    auc_roc: float
    auc_pr: float
    capture: pd.DataFrame


def capture_table(y_true: pd.Series, proba: np.ndarray, shares=(0.1, 0.2, 0.3, 0.5)) -> pd.DataFrame:
    """% das saídas reais capturadas ao priorizar os X% de maior risco previsto."""
    order = np.argsort(-proba)
    y_sorted = np.asarray(y_true)[order]
    total = y_sorted.sum()
    rows = []
    for share in shares:
        k = int(round(len(y_sorted) * share))
        hits = y_sorted[:k].sum()
        rows.append({
            "publico_priorizado": share * 100,
            "saidas_capturadas": hits / total * 100,
            "precisao": hits / k * 100,
            "lift": (hits / total) / share,
        })
    return pd.DataFrame(rows)


def evaluate_holdout(model: Pipeline, X_train, X_test, y_train, y_test) -> HoldoutResult:
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    return HoldoutResult(
        model=model,
        y_test=y_test,
        proba=proba,
        auc_roc=roc_auc_score(y_test, proba),
        auc_pr=average_precision_score(y_test, proba),
        capture=capture_table(y_test, proba),
    )


def model_performance_plot(result: HoldoutResult):
    """Curva ROC e curva de captura na base de teste."""
    fig, (ax_roc, ax_cap) = plt.subplots(1, 2, figsize=(14, 6), dpi=200, gridspec_kw={"wspace": 0.3})

    fpr, tpr, _ = roc_curve(result.y_test, result.proba)
    ax_roc.plot([0, 1], [0, 1], color=tv.MUTED, linestyle=(0, (5, 3)), linewidth=1.2)
    ax_roc.plot(fpr, tpr, color=tv.ACCENT, linewidth=2.2)
    ax_roc.fill_between(fpr, tpr, alpha=0.08, color=tv.ACCENT)
    ax_roc.text(0.55, 0.3, f"AUC = {result.auc_roc:.2f}".replace(".", ","), fontsize=15, fontweight="bold", color=tv.INK)
    ax_roc.text(0.55, 0.22, "0,5 = aleatório · 1 = perfeito", fontsize=9.5, color=tv.MUTED)
    ax_roc.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos")
    ax_roc.set_title("Curva ROC (base de teste)")
    ticks = np.linspace(0, 1, 6)
    ax_roc.set_xticks(ticks, [f"{t:.1f}".replace(".", ",") for t in ticks])
    ax_roc.set_yticks(ticks, [f"{t:.1f}".replace(".", ",") for t in ticks])
    ax_roc.spines["left"].set_visible(True)
    ax_roc.spines[["left", "bottom"]].set_color(tv.GRID)
    ax_roc.grid(color=tv.GRID, linewidth=0.6)

    order = np.argsort(-result.proba)
    y_sorted = np.asarray(result.y_test)[order]
    share = np.arange(1, len(y_sorted) + 1) / len(y_sorted) * 100
    captured = np.cumsum(y_sorted) / y_sorted.sum() * 100
    ax_cap.plot([0, 100], [0, 100], color=tv.MUTED, linestyle=(0, (5, 3)), linewidth=1.2)
    ax_cap.plot(np.r_[0, share], np.r_[0, captured], color=tv.ACCENT, linewidth=2.2)
    highlight = result.capture.loc[result.capture["publico_priorizado"] == 20].iloc[0]
    ax_cap.scatter([20], [highlight["saidas_capturadas"]], s=60, color=tv.ACCENT, zorder=3, edgecolor=tv.BG, linewidth=1.5)
    ax_cap.annotate(
        f"Priorizando 20% do quadro,\ncaptura {tv.pct(highlight['saidas_capturadas'], 0)} das saídas",
        (20, highlight["saidas_capturadas"]), xytext=(3, 86),
        fontsize=10.5, color=tv.INK, arrowprops={"arrowstyle": "-", "color": tv.MUTED, "linewidth": 0.8},
    )
    ax_cap.text(62, 52, "seleção aleatória", fontsize=9.5, color=tv.MUTED, rotation=33)
    ax_cap.set(xlim=(0, 100), ylim=(0, 102), xlabel="% do quadro priorizado (maior risco primeiro)",
               ylabel="% das saídas capturadas")
    ax_cap.set_title("Curva de captura (base de teste)")
    ax_cap.spines["left"].set_visible(True)
    ax_cap.spines[["left", "bottom"]].set_color(tv.GRID)
    ax_cap.grid(color=tv.GRID, linewidth=0.6)

    fig.subplots_adjust(top=0.78, bottom=0.14, left=0.06, right=0.97)
    tv.figure_header(
        fig,
        "Modelo preditivo de risco de saída",
        "Regressão logística avaliada em 25% da base, separada antes do treino e nunca vista pelo modelo",
        note="Fonte: Base_RH.xlsx (dados fictícios) · Base de teste: 368 colaboradores, 59 saídas",
    )
    return fig

