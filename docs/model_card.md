# Model Card - OrbitShield Risk AI

## Nome do modelo

XGBClassifier

## Finalidade

Classificar o risco orbital de um nanossatelite em `LOW`, `MEDIUM` ou `HIGH` a partir de variaveis orbitais, telemetria e capacidade operacional.

## Entrada esperada

A aplicacao espera as seguintes entradas:

- `object_type`
- `distance_km`
- `relative_velocity_kms`
- `object_size_m`
- `altitude_km`
- `inclination_deg`
- `orbit_density`
- `battery_level`
- `internal_temperature`
- `signal_strength`
- `cpu_usage`
- `time_since_last_contact_min`
- `sensor_health`
- `fuel_level`
- `maneuver_capacity`
- `collision_probability`

## Saida esperada

- classe prevista: `LOW`, `MEDIUM` ou `HIGH`
- probabilidades por classe
- mensagem explicativa resumida

## Dados usados

O modelo foi treinado com um dataset sintetico de 2.400 linhas e 19 colunas, gerado de forma reproduzivel por `src/generate_dataset.py` com `random_state=42`.

## Metricas

- melhor modelo: `XGBClassifier`
- metrica principal: `f1_macro`
- `f1_macro = 0.8757`
- `accuracy = 0.8750`
- `precision_macro = 0.8772`
- `recall_macro = 0.8750`

## Limitacoes

- dados sinteticos e nao operacionais
- escopo academico e demonstrativo
- comportamento dependente das regras usadas para gerar o dataset
- nao substitui monitoramento orbital real

## Uso recomendado

Uso recomendado para demonstracao academica de classificacao multiclasse, comparacao de modelos, interpretabilidade e deploy simplificado em Streamlit no contexto da disciplina GAIE.

## Observacao

Este modelo e um prototipo academico treinado com dados sinteticos.
