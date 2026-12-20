<div align="center">

# Análise de Turnover de Colaboradores

**Quem sai, por que sai e como antecipar: análise exploratória, testes estatísticos, regressão logística e modelo preditivo sobre dados de RH.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)](https://matplotlib.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)](Turnover.ipynb)
[![License: MIT](https://img.shields.io/badge/licença-MIT-22C55E)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JuniaBS/turnover-analysis/blob/main/Turnover.ipynb)

[Problema](#-problema-de-negócio) ·
[Principais resultados](#-principais-resultados) ·
[Modelagem](#-modelagem) ·
[Recomendações](#-recomendações) ·
[Metodologia](#-metodologia) ·
[Como executar](#-como-executar)

</div>

![Panorama: 1.470 colaboradores, 237 desligamentos, 16,1% de turnover, 2,9x mais saídas entre quem faz hora extra e 35% de turnover entre quem tem até 1 ano de casa](assets/figures/01-panorama.png)

## 🎯 Problema de negócio

O turnover gera custos diretos (rescisões, recrutamento, treinamento) e indiretos (perda de produtividade e de conhecimento). Para agir de forma preventiva, a área de RH precisa saber **quais perfis e condições de trabalho estão associados à saída de colaboradores**.

Este projeto analisa uma base de **1.470 colaboradores** com 21 variáveis demográficas, profissionais e comportamentais para responder:

1. Qual é a taxa geral de turnover?
2. Quais grupos apresentam taxas de desligamento acima da média?
3. Hora extra, equilíbrio entre vida pessoal e profissional, satisfação e salário estão associados à saída?
4. Quais variáveis têm a associação **estatisticamente mais forte** com o turnover?
5. Qual o efeito de cada fator **isoladamente**, controlando pelos demais?
6. É possível **prever** quem tem maior risco de sair?

> Os dados são **fictícios** e foram usados exclusivamente para estudo e portfólio.

## 📊 Principais resultados

### 1. Hora extra, salário e tempo de casa são os principais sinais de risco

![Taxa de turnover por grupo em seis fatores, com a média geral como referência](assets/figures/02-fatores-de-risco.png)

- Quem **faz hora extra** sai **2,9 vezes mais**: 30,5% contra 10,4%.
- **Equilíbrio de vida "Ruim"** (31,2%) e **satisfação "Baixa"** (25,4%) ficam bem acima da média de 16,1%.
- **Jovens de 18 a 25 anos** (35,8%) e **solteiros** (25,5%) são os perfis demográficos com maior taxa de saída.

### 2. A combinação crítica: hora extra + salário baixo

![Mapa de calor do turnover por hora extra e faixa salarial](assets/figures/03-hora-extra-x-salario.png)

Entre quem ganha **até R$ 2,5 mil e faz hora extra**, **68,6%** deixaram a empresa: mais de 4 vezes a média. Em todas as faixas salariais, fazer hora extra pelo menos dobra a taxa de saída.

### 3. O primeiro ano é o período mais vulnerável

![Taxa de turnover por tempo de empresa](assets/figures/04-tempo-de-empresa.png)

**34,9%** de quem tem até 1 ano de casa saiu. A taxa cai de forma consistente com o tempo de empresa, até 8,1% acima de 10 anos.

### 4. O que mais pesa, estatisticamente

![Ranking de associação com o turnover pelo V de Cramér](assets/figures/05-forca-de-associacao.png)

O teste qui-quadrado confirma: **hora extra, tempo de empresa e faixa salarial** têm as associações mais fortes. **Gênero e formação não apresentam associação significativa** (p > 0,05), portanto não devem orientar ações de retenção.

## 🤖 Modelagem

### Regressão logística: o efeito de cada fator, controlando pelos demais

![Odds ratios da regressão logística com intervalos de confiança](assets/figures/06-odds-ratios.png)

Idade, salário e tempo de casa andam juntos, então a comparação simples pode confundir efeitos. A regressão logística isola cada um:

- **Hora extra é o fator mais forte:** mesmo comparando pessoas com salário, idade e tempo de casa iguais, a chance de saída é **5,1 vezes maior**.
- **Equilíbrio ruim (2,8x), satisfação baixa (2,7x), não possuir ações (2,6x) e viajar frequentemente (2,3x)** têm efeitos fortes e independentes.
- Cada **ano sem promoção** aumenta a chance de saída em 16%.
- **Estado civil deixa de ser significativo:** a taxa maior entre solteiros era explicada por idade e participação acionária.

### Modelo preditivo de risco de saída

![Curva ROC e curva de captura do modelo na base de teste](assets/figures/07-modelo-preditivo.png)

| Etapa | Resultado |
|:--|:--|
| Comparação por validação cruzada (5 folds, só no treino) | Regressão logística (AUC 0,81) > Gradient Boosting (0,80) > Random Forest (0,80) |
| Avaliação final na base de teste (25%, nunca vista no treino) | **AUC-ROC 0,81** · AUC-PR 0,54 (aleatório: 0,16) |
| Uso prático | Priorizando os **20% de maior risco**, o RH alcança **56% das saídas** (2,8x uma seleção aleatória) |

O modelo mais simples venceu: com uma base pequena, a regressão logística generaliza melhor e ainda é **interpretável**.

## 💡 Recomendações

| Achado | Evidência | Ação sugerida para RH |
|:--|:--|:--|
| Hora extra é o fator mais associado à saída | 30,5% vs. 10,4%; OR = 5,1 | Monitorar horas extras recorrentes e revisar o dimensionamento das equipes |
| Salário baixo + hora extra é a combinação crítica | 68,6% (n = 70) | Priorizar revisão salarial e de jornada nesse grupo |
| O primeiro ano concentra as saídas | 34,9% com até 1 ano | Fortalecer onboarding, mentoria e check-ins de 30/60/90 dias |
| Participação acionária retém | 24,4% sem ações vs. < 10% com 1–2 lotes | Avaliar ampliar incentivos de longo prazo |
| Estagnação na carreira pesa | +16% de chance por ano sem promoção | Revisar trilhas de carreira e critérios de promoção |
| Equilíbrio e satisfação baixos sinalizam risco | 31,2% e 25,4% | Usar a pesquisa de clima como indicador antecedente de saída |
| O risco pode ser antecipado | Top 20% de risco concentra 56% das saídas | Usar o score para direcionar **programas** preventivos |

> Os números indicam **associações**, não causalidade. Devem orientar políticas de retenção, nunca decisões individuais sobre colaboradores.

## 🔬 Metodologia

1. **Preparação:** leitura da aba `Base` da planilha, verificação de nulos, duplicados e tipos; criação de faixas de idade, salário e tempo de empresa.
2. **Taxa por grupo:** desligamentos ÷ total do grupo, sempre acompanhada do tamanho da amostra (`n`).
3. **Incerteza:** intervalo de confiança de 95% pelo **método de Wilson**, adequado para proporções e grupos pequenos.
4. **Teste de associação:** **qui-quadrado de independência** entre cada variável e o turnover, com o **V de Cramér** para comparar a força das associações em uma mesma escala.
5. **Regressão logística** (statsmodels) com 14 variáveis para estimar *odds ratios* ajustados, com IC 95%.
6. **Modelo preditivo:** separação estratificada treino/teste (75/25), comparação de 3 algoritmos por validação cruzada de 5 folds e avaliação final única na base de teste (AUC-ROC, AUC-PR e curva de captura).
7. **Comunicação:** gráficos com uma única cor de destaque para grupos acima da média e a média geral como linha de referência.

<details>
<summary><b>Dicionário de dados</b></summary>

| Variável | Descrição |
|:--|:--|
| `Funcionário_deixou_a_empresa` | Variável-alvo: se o colaborador deixou a empresa (Sim/Não) |
| `Idade` | Idade do colaborador |
| `Frequência de Viagens` | Frequência de viagens a trabalho |
| `Distância_do_trabalho` | Distância em km até o trabalho |
| `Formação` | Nível de formação |
| `E-Sat` | Satisfação com o clima organizacional |
| `Gênero` | Gênero do colaborador (H/M) |
| `Estado_Civil` | Estado civil |
| `Salário` | Salário mensal |
| `Qte_Empresas_Trabalhadas` | Quantidade de empresas em que já trabalhou |
| `Faz_hora_extras?` | Se costuma fazer hora extra |
| `Perc_de_aumento` | Percentual de aumento salarial de 2018 a 2019 |
| `Qte_ações_da_empresa` | Quantidade de lotes de ações da empresa |
| `Tempo_de_carreira` | Anos de carreira |
| `Horas_de_treinamento` | Horas de treinamento no último ano |
| `Equilibrio_de_Vida` | Nota para o equilíbrio entre vida pessoal e profissional |
| `Tempo_de_empresa` | Anos na empresa |
| `Anos_no_mesmo_cargo` | Anos no cargo atual |
| `Anos_desde_a_ultima_promocao` | Anos desde a última promoção |
| `Anos_com_o_mesmo_chefe` | Anos com o mesmo gestor |

</details>

## 🛠️ Tecnologias

| Etapa | Ferramentas |
|:--|:--|
| Manipulação de dados | Pandas, NumPy |
| Estatística | SciPy (qui-quadrado), statsmodels (regressão logística), intervalo de Wilson |
| Machine learning | scikit-learn (regressão logística, Random Forest, Gradient Boosting, validação cruzada) |
| Visualização | Matplotlib, Seaborn |
| Ambiente | Jupyter Notebook, Google Colab |

## 🚀 Como executar

```bash
git clone https://github.com/JuniaBS/turnover-analysis.git
cd turnover-analysis
pip install -r requirements.txt
jupyter notebook Turnover.ipynb
```

Execute o notebook a partir da raiz do repositório: ele lê `Base_RH.xlsx` e importa as funções de `scripts/turnover_viz.py`. No Google Colab, clone o repositório antes de executar (`!git clone https://github.com/JuniaBS/turnover-analysis.git` e `%cd turnover-analysis`).

Para recriar as figuras deste README:

```bash
python scripts/generate_figures.py
```

## 📁 Estrutura do projeto

```text
.
├── Turnover.ipynb              # análise completa, com narrativa
├── Base_RH.xlsx                # base de dados (abas Base e Metadados)
├── scripts/
│   ├── turnover_viz.py         # carga dos dados, métricas, testes e gráficos
│   ├── turnover_model.py       # regressão logística e modelo preditivo
│   └── generate_figures.py     # gera as figuras do README
├── assets/figures/             # figuras usadas no README
├── requirements.txt
└── LICENSE
```

## ⚠️ Limitações

- A base é fictícia e representa um único recorte no tempo.
- Mesmo a regressão logística estima associações ajustadas, não efeitos causais: variáveis não observadas (gestão, área, cargo) podem influenciar os resultados.
- Grupos pequenos (n < 100) têm intervalos de confiança largos.
- O modelo foi validado em uma única base; em uso real, precisaria ser monitorado e recalibrado periodicamente.
- Os resultados devem orientar políticas de retenção, nunca decisões individuais sobre colaboradores.

## 📄 Licença

Distribuído sob a licença MIT. Veja [`LICENSE`](LICENSE) para mais detalhes.

## 📬 Contato

Os meus canais de contato estão no meu perfil do GitHub: **[github.com/JuniaBS](https://github.com/JuniaBS)**.
Feedbacks e sugestões também são bem-vindos via [issues](https://github.com/JuniaBS/turnover-analysis/issues).

---

<div align="center">

Desenvolvido por **[JuniaBS](https://github.com/JuniaBS)**

</div>
