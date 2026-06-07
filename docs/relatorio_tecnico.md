# Relatorio Tecnico - OrbitShield Risk AI

## 1. Titulo do projeto

OrbitShield Risk AI

## 2. Contexto da Global Solution

Este projeto integra a entrega da disciplina Generative AI For Engineering (GAIE) da Global Solution 2026 FIAP. O foco da solucao e demonstrar como tecnicas de machine learning e apoio de IA generativa podem ser aplicados em um problema de engenharia com contexto espacial.

## 3. Problema

O problema tratado e a classificacao do risco orbital de um nanossatelite durante aproximacoes com outros objetos espaciais. A saida desejada e uma classe entre `LOW`, `MEDIUM` e `HIGH`, de modo a apoiar priorizacao de alertas e tomada de decisao operacional.

## 4. Solucao proposta

A solucao consiste em um pipeline de ML que gera um dataset sintetico reproduzivel, realiza preprocessamento estruturado, compara tres modelos de classificacao e disponibiliza o melhor modelo em uma aplicacao Streamlit para uso interativo. A interface tambem expõe metricas e artefatos de interpretabilidade para facilitar a avaliacao tecnica.

## 5. Descricao do dataset

O dataset utilizado e sintetico e foi estruturado com apoio de IA generativa para representar um cenario plausivel de risco orbital, telemetria de nanossatelite e presenca de detritos espaciais.

Caracteristicas principais:

- 2.400 linhas
- 19 colunas
- geracao reproduzivel por `src/generate_dataset.py`
- `random_state=42`
- classes finais `LOW`, `MEDIUM` e `HIGH`

As colunas incluem atributos orbitais, telemetria, saude de sensores, combustivel, capacidade de manobra e probabilidade sintetica de colisao.

## 6. Pipeline de ML

O pipeline implementado segue as etapas abaixo:

1. Geracao do dataset sintetico.
2. Separacao entre features e target `risk_level`.
3. Remocao de `satellite_id` e `risk_score` para evitar identificacao irrelevante e vazamento.
4. Divisao treino/teste com `test_size=0.3`, `random_state=42` e `stratify=y`.
5. Preprocessamento com `StandardScaler`, `OneHotEncoder`, `ColumnTransformer` e `Pipeline`.
6. Treino e avaliacao de `LogisticRegression`, `MLPClassifier` e `XGBClassifier`.
7. Comparacao por `accuracy`, `precision_macro`, `recall_macro` e `f1_macro`.
8. Persistencia do melhor modelo e dos metadados.
9. Exibicao de resultados e interpretabilidade no app Streamlit.

## 7. Modelos avaliados

Foram avaliados os seguintes modelos:

- `LogisticRegression`
- `MLPClassifier`
- `XGBClassifier`

A comparacao foi mantida exatamente dentro do escopo original da entrega.

## 8. Resultados

Resultado consolidado atual:

- Melhor modelo: `XGBClassifier`
- Metrica principal: `f1_macro`
- Melhor valor atual: `0.8757`

Resumo das metricas:

| Modelo | Accuracy | Precision Macro | Recall Macro | F1 Macro |
|---|---:|---:|---:|---:|
| XGBClassifier | 0.8750 | 0.8772 | 0.8750 | 0.8757 |
| Logistic Regression | 0.8722 | 0.8754 | 0.8722 | 0.8732 |
| MLPClassifier | 0.8681 | 0.8697 | 0.8681 | 0.8687 |

O XGBoost foi selecionado por apresentar o maior `f1_macro`, mantendo o melhor equilibrio entre as tres classes.

## 9. Interpretabilidade com SHAP

A interpretabilidade foi aplicada ao modelo final selecionado. O arquivo `outputs/feature_importance_xgboost.png` resume a importancia das variaveis no XGBoost, enquanto `outputs/shap_summary.png` mostra o comportamento global das contribuicoes das features.

O SHAP foi utilizado para identificar quais variaveis mais influenciaram as previsoes do modelo.

## 10. Funcionamento do app

O app Streamlit em `app.py` funciona como camada de demonstracao e deploy academico da solucao.

A aplicacao foi organizada em quatro abas:

- `Predicao`: preenche dados manualmente ou via cenarios prontos.
- `Metricas`: consulta `outputs/metrics_comparison.csv` e a matriz de confusao do XGBoost.
- `Interpretabilidade`: exibe importancia de features e grafico SHAP.
- `Sobre o projeto`: resume contexto, problema, dataset, modelos e deploy.

Na aba de predicao, o avaliador pode testar rapidamente cenarios seguro, moderado e critico sem preencher todos os campos do zero.

## 11. Limitacoes

- O dataset e sintetico e nao representa dados operacionais reais de satelites em producao.
- As classes derivam de regras sinteticas e de um escore interno de risco.
- O app demonstra um prototipo academico local, nao uma integracao com sistemas reais de missao.
- As metricas refletem o ambiente controlado do dataset atual.

## 12. Conclusao tecnica

A entrega demonstra um pipeline de ML coerente com o problema proposto, com dataset sintetico reproduzivel, comparacao objetiva entre modelos, selecao do melhor classificador por `f1_macro`, interpretabilidade com SHAP e deploy demonstrativo em Streamlit. O projeto atende ao escopo da GAIE sem alterar tema, modelos ou criterio principal de avaliacao.
