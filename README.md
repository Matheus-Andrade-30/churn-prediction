# 📡 Previsão de Churn com Machine Learning

Projeto completo de Machine Learning para prever o **churn** (cancelamento) de clientes de telecomunicações, com pipeline de dados, comparação de modelos, explicabilidade via SHAP e aplicação interativa em Streamlit.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Demonstração

A aplicação permite simular o risco de churn de um cliente em tempo real, com explicação visual dos fatores que mais influenciam a predição:

- Formulário com dados do cliente (contrato, serviços, cobranças)
- Probabilidade de churn com indicador de risco (🟢 Baixo / 🟡 Médio / 🔴 Alto)
- Gráfico SHAP waterfall explicando os fatores da predição

---

## Tecnologias

| Categoria | Ferramentas |
|---|---|
| Linguagem | Python 3.12 |
| Modelagem | scikit-learn, XGBoost, LightGBM |
| Explicabilidade | SHAP |
| Visualização | Matplotlib, Seaborn |
| Aplicação | Streamlit |
| Testes | Pytest |

---

## Estrutura do Projeto

```
churn-prediction/
├── app.py                  # Aplicação Streamlit
├── generate_data.py        # Gerador do dataset sintético
├── requirements.txt
├── data/
│   ├── raw/                # Dataset original
│   └── processed/          # Dados pré-processados
├── src/
│   ├── data/
│   │   ├── loader.py       # Carregamento de dados
│   │   └── preprocessor.py # Limpeza, encoding, split, scaling
│   ├── features/
│   │   └── feature_engineering.py  # Features derivadas
│   ├── models/
│   │   └── trainer.py      # Treinamento e seleção de modelos
│   ├── evaluation/
│   │   └── metrics.py      # Métricas e visualizações
│   ├── utils/
│   │   └── helpers.py      # Funções auxiliares
│   └── main.py             # Pipeline completo
├── models/                 # Modelos serializados (.joblib)
├── notebooks/
│   └── 01_eda.ipynb        # Análise exploratória
├── reports/
│   └── figures/            # Gráficos gerados
└── tests/
    └── test_preprocessor.py
```

---

## Pipeline de ML

```
Dados brutos → EDA → Pré-processamento → Feature Engineering
    → Treinamento (6 modelos) → Avaliação → Melhor modelo → App
```

**Modelos comparados:**
- Regressão Logística
- Árvore de Decisão
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

**Métricas de avaliação:** AUC-ROC, F1-Score, Precision, Recall, Accuracy

---

## Como Executar

### Pré-requisitos
- Python 3.10+
- pip

### Instalação

```bash
git clone https://github.com/SEU_USUARIO/churn-prediction.git
cd churn-prediction
pip install -r requirements.txt
```

### Executar o pipeline de treinamento

```bash
# Gerar dataset sintético
python generate_data.py

# Rodar pipeline completo (pré-processamento → treinamento → avaliação)
python src/main.py
```

### Executar a aplicação

```bash
streamlit run app.py
```

Acesse em `http://localhost:8501`

---

## Dataset

Dataset sintético de **5.000 clientes** gerado com padrões realistas de churn em telecomunicações:

- 21 features: dados demográficos, serviços contratados, tipo de contrato e cobranças
- Taxa de churn aproximada de 27% (desbalanceamento realista)
- Features derivadas: `tenure_group`, `charges_ratio`, `services_count`

---

## Resultados

Os gráficos gerados pelo pipeline ficam em `reports/figures/`, incluindo:
- Distribuição das variáveis e taxa de churn por categoria
- Curvas ROC comparando todos os modelos
- Matrizes de confusão
- Gráficos SHAP (bar e summary) para os melhores modelos

---

## Licença

MIT License — sinta-se livre para usar, modificar e distribuir.
