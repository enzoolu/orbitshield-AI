# Data Generation Prompt

Este projeto utiliza um dataset sintetico.

O conjunto de dados foi estruturado com apoio de IA generativa para definir o cenario, as variaveis e as relacoes plausiveis entre risco orbital, telemetria de nanossatelite e presenca de detritos espaciais.

A geracao final do dataset e deterministica e reproduzivel por meio do script `src/generate_dataset.py`, que utiliza `random_state=42` para recriar o mesmo arquivo `data/orbitshield_orbital_risk_dataset.csv`.

O dataset simula:

- risco orbital em aproximacoes com objetos espaciais;
- telemetria operacional de um nanossatelite;
- condicoes associadas a detritos espaciais, satelites inativos, corpos de foguete e objetos desconhecidos.

Dimensoes atuais do dataset:

- 2.400 linhas;
- 19 colunas.

A estrutura contem atributos orbitais, sinais de telemetria, estado operacional e a classe final `risk_level`, com categorias `LOW`, `MEDIUM` e `HIGH`.
