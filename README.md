# OrbitShield Risk AI

Projeto da disciplina **Generative AI For Engineering (GAIE)** da Global Solution 2026 FIAP, dentro do ecossistema OrbitShield.

## Visao geral

O modulo **OrbitShield Risk AI** classifica o risco orbital de um nanossatelite durante aproximacoes com objetos espaciais. O alvo do problema e `risk_level`, com tres classes:

- `LOW`
- `MEDIUM`
- `HIGH`

O pipeline usa dados orbitais e de telemetria para apoiar a priorizacao de alertas e a tomada de decisao operacional.

## Dataset sintetico

O dataset deste projeto e sintetico e foi estruturado com apoio de IA generativa para representar um cenario plausivel de risco orbital, telemetria de nanossatelite e interacao com detritos espaciais.

A geracao e reprodutivel por `src/generate_dataset.py`, com `random_state=42`.

Arquivo gerado:

- `data/orbitshield_orbital_risk_dataset.csv`

Resumo do dataset:

- 2.400 linhas
- 19 colunas
- classes balanceadas por `pd.qcut`
- documentacao complementar em `data_generation_prompt.md`

## Colunas principais

| Coluna | Descricao |
|---|---|
| `satellite_id` | Identificador do nanossatelite |
| `object_type` | Tipo do objeto detectado |
| `distance_km` | Distancia entre o satelite e o objeto |
| `relative_velocity_kms` | Velocidade relativa |
| `object_size_m` | Tamanho estimado do objeto |
| `altitude_km` | Altitude orbital |
| `inclination_deg` | Inclinacao orbital |
| `orbit_density` | Densidade sintetica de objetos na regiao |
| `battery_level` | Nivel de bateria |
| `internal_temperature` | Temperatura interna |
| `signal_strength` | Intensidade do sinal |
| `cpu_usage` | Uso de CPU |
| `time_since_last_contact_min` | Tempo desde o ultimo contato |
| `sensor_health` | Estado dos sensores |
| `fuel_level` | Nivel de combustivel |
| `maneuver_capacity` | Capacidade de manobra |
| `collision_probability` | Probabilidade sintetica de colisao |
| `risk_score` | Escore auxiliar para construcao do target |
| `risk_level` | Classe final do problema |

## Pipeline de modelagem

1. Geracao do dataset sintetico em `src/generate_dataset.py`
2. Remocao de `satellite_id` e `risk_score`
3. Split treino/teste com `test_size=0.3`, `random_state=42` e `stratify=y`
4. Preprocessamento com `StandardScaler`, `OneHotEncoder`, `ColumnTransformer` e `Pipeline`
5. Treino e comparacao de `LogisticRegression`, `MLPClassifier` e `XGBClassifier`
6. Selecao do melhor modelo por `f1_macro`
7. Persistencia de artefatos para previsao e app Streamlit

## Resultados atuais

Melhor modelo: **XGBClassifier**

F1 macro do melhor modelo: **0.8757**

| Modelo | Accuracy | Precision Macro | Recall Macro | F1 Macro |
|---|---:|---:|---:|---:|
| XGBClassifier | 0.8750 | 0.8772 | 0.8750 | 0.8757 |
| Logistic Regression | 0.8722 | 0.8754 | 0.8722 | 0.8732 |
| MLPClassifier | 0.8681 | 0.8697 | 0.8681 | 0.8687 |

Fonte das metricas:

- `outputs/metrics_comparison.csv`
- `models/model_metadata.json`

## Principais outputs gerados

- `data/orbitshield_orbital_risk_dataset.csv`
- `models/best_model.pkl`
- `models/label_encoder.pkl`
- `models/model_metadata.json`
- `outputs/metrics_comparison.csv`
- `outputs/risk_level_distribution.png`
- `outputs/confusion_matrix_logistic_regression.png`
- `outputs/confusion_matrix_mlp.png`
- `outputs/confusion_matrix_xgboost.png`
- `outputs/feature_importance_xgboost.png`
- `outputs/shap_summary.png`
- `outputs/pca_risk_classes.png`
- `notebooks/orbitshield_gaie_training.ipynb`

## Como executar

### Instalar dependencias

```bash
pip install -r requirements.txt
```

### Gerar dataset

```bash
python src/generate_dataset.py
```

### Treinar modelos

```bash
python src/train_models.py
```

### Rodar predicao exemplo

```bash
python src/predict.py
```

### Rodar o app

```bash
streamlit run app.py
```

## Como validar a entrega

Execute os comandos abaixo, nesta ordem:

```bash
python src/generate_dataset.py
python src/train_models.py
python src/predict.py
python -m py_compile app.py src/generate_dataset.py src/train_models.py src/predict.py
```

Validacoes esperadas:

1. `src/generate_dataset.py` recria `data/orbitshield_orbital_risk_dataset.csv` com 2.400 linhas e 19 colunas.
2. `src/train_models.py` recalcula metricas, salva o melhor modelo e atualiza os arquivos em `models/` e `outputs/`.
3. `src/predict.py` imprime uma predicao exemplo completa com dados de entrada, classe prevista e mensagem explicativa.
4. `py_compile` confirma que `app.py` e os scripts principais estao sintaticamente validos.

## Demonstracao da aplicacao

A aplicacao Streamlit em `app.py` organiza a experiencia do avaliador em quatro abas:

- `Predicao`: previsao manual e teste rapido por cenarios prontos.
- `Metricas`: tabela de resultados e matriz de confusao do XGBoost.
- `Interpretabilidade`: importancia das features e resumo SHAP.
- `Sobre o projeto`: contexto tecnico e demonstracao do deploy academico.

## Cenarios de teste no app

A aba `Predicao` possui cenarios prontos para acelerar a avaliacao:

- `Cenario seguro`: valores operacionais estaveis e menor pressao orbital.
- `Cenario moderado`: sinais intermediarios de risco e necessidade de monitoramento.
- `Cenario critico`: aproximacao agressiva, sensores comprometidos e baixa capacidade de resposta.

Esses cenarios servem para demonstrar rapidamente o comportamento do modelo sem preencher todos os campos manualmente.

## App Streamlit

A interface em `app.py` permite:

- preencher dados orbitais e operacionais manualmente;
- testar cenarios prontos;
- prever `LOW`, `MEDIUM` ou `HIGH`;
- exibir explicacao textual simples;
- visualizar probabilidades por classe;
- consultar metricas e artefatos de interpretabilidade.

## Documentacao complementar

- `docs/relatorio_tecnico.md`
- `docs/model_card.md`
- `docs/arquitetura_orbitshield.md`

## Estrutura do projeto

```text
orbitshield-AI/
|-- app.py
|-- requirements.txt
|-- README.md
|-- CHECKLIST_CRITERIOS.md
|-- data_generation_prompt.md
|-- docs/
|   |-- relatorio_tecnico.md
|   |-- model_card.md
|   `-- arquitetura_orbitshield.md
|-- data/
|   `-- orbitshield_orbital_risk_dataset.csv
|-- notebooks/
|   `-- orbitshield_gaie_training.ipynb
|-- models/
|   |-- best_model.pkl
|   |-- label_encoder.pkl
|   `-- model_metadata.json
|-- src/
|   |-- generate_dataset.py
|   |-- predict.py
|   |-- train_models.py
|   `-- __init__.py
`-- outputs/
    |-- metrics_comparison.csv
    |-- risk_level_distribution.png
    |-- confusion_matrix_logistic_regression.png
    |-- confusion_matrix_mlp.png
    |-- confusion_matrix_xgboost.png
    |-- feature_importance_xgboost.png
    |-- shap_summary.png
    `-- pca_risk_classes.png
```

## Entrega

### Aplicacao publicada

- Link: `orbitshield-ai.streamlit.app`

### Integrantes

| Nome | RM |
|---|---|
| João Pedro Cruz | `RM98650` |
| Tiago Paulino | `RM551169` |
| Victor Eid | `RM98668` |
| Enzo Luiz Goulart | `RM99666` |
