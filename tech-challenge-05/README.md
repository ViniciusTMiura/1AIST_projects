# Tech Challenge 05 — Datathon Passos Mágicos (Databricks + MLOps)

Passo a passo para executar o Datathon da Fase 5, montado a partir do enunciado
*"Datathon Fase 5 Databricks + Passos Mágicos - AI Scientist"*.

## Missão

Construir e implantar **na Databricks** um pipeline de Machine Learning reproduzível
que estime um resultado educacional (definido pela equipe) com os dados da ONG
Passos Mágicos, cobrindo o ciclo completo:

```
dados → features → treino → avaliação → registro → deploy → inferência → monitoramento
```

> **O foco principal é o deploy.** A entrega só está completa quando houver
> evidência de que uma versão validada do modelo foi **registrada** e
> **disponibilizada para inferência**.

> **Uso responsável:** as previsões são *sinais de apoio à investigação
> pedagógica*, nunca rótulos definitivos sobre um estudante nem substitutos da
> avaliação humana.

### Links

| Recurso | Link |
|---|---|
| Base de dados + dicionário | https://github.com/FIAP/Pos_Tech_DTAT/tree/main/Fase%205/Datathon |
| Databricks Free Edition | https://www.databricks.com/learn/free-edition |
| Documentação do Model Serving | https://docs.databricks.com/aws/en/machine-learning/model-serving |
| Sobre a ONG | https://passosmagicos.org.br/quem-somos/ |

---

## Notebooks prontos

Os três notebooks ficam em [`notebooks/`](notebooks/), no formato Jupyter (`.ipynb`). Ao clonar o repositório num **Git folder** do workspace, o Databricks os abre como notebooks; também abrem no VS Code/Jupyter para leitura.

| Notebook | O que faz | Tabelas / artefatos gerados |
|---|---|---|
| [`01_data_quality_and_features`](notebooks/01_data_quality_and_features.ipynb) | definição do problema, ingestão, EDA, harmonização 2022–2025, ~118 checagens de qualidade, features e alvo sem vazamento | `pede_bronze`, `pede_silver`, `dq_resultados`, `pede_gold_treino`, `pede_gold_escoragem` |
| [`02_train_and_evaluate`](notebooks/02_train_and_evaluate.ipynb) | quality gate pré-registrado, baselines (trivial e heurística INDE), 8 candidatos no MLflow, threshold, análise de erros/viés, teste fora do tempo, modelo pyfunc com validação de entrada | runs MLflow + `ultimo_modelo_final.json` |
| [`03_register_and_inference`](notebooks/03_register_and_inference.ipynb) | registro no Unity Catalog + alias `champion`, 9 testes de entrada, inferência em lote, deploy em Model Serving (com fallback), chamadas REST, cliente, monitoramento (PSI, log, desempenho realizado) | `predicoes_lote`, `log_inferencias`, `monitor_drift`, `testes_validacao_entrada` |

**Problema definido:** prever se o estudante estará na **Pedra Quartzo (INDE < 6) no ano seguinte**, a partir dos indicadores do ano corrente. Split temporal: treino 2022→23, validação 2023→24, teste 2024→25.

**Como executar**
1. Workspace → *New → Git folder* → URL deste repositório.
2. Abra o `01_...` e rode tudo (*Run all*). Os widgets no topo definem catálogo (`workspace`), schema (`passos_magicos`) e volume (`raw`). Se o download do GitHub falhar, faça upload do `.xlsx` para o volume `raw` com o nome `BASE_DE_DADOS_PEDE_DATATHON.xlsx`.
3. Rode o `02_...` e depois o `03_...`, na ordem. O 03 só registra e implanta se o quality gate do 02 tiver aprovado.
4. Opcional: crie o secret `passos_magicos/salt_id` para o hash do identificador do aluno.

---

## Etapa 0 — Preparar o ambiente

- [ ] Acessar https://www.databricks.com/learn/free-edition e clicar em **"Sign up for Free Edition"**.
- [ ] Concluir o cadastro e entrar no workspace.
- [ ] Levantar quais recursos estão habilitados na conta:
  - [ ] Notebooks e compute (serverless?)
  - [ ] Tabelas Delta / Unity Catalog
  - [ ] Experimentos MLflow
  - [ ] Registro de modelos (Unity Catalog ou Workspace Model Registry)
  - [ ] **Model Serving** (verifique isso antes de planejar o deploy)
  - [ ] Jobs agendados
- [ ] Registrar neste README, na seção [Limitações do ambiente](#limitações-do-ambiente), tudo o que **não** estiver disponível e qual alternativa será usada.
- [ ] Criar o repositório no GitHub com a estrutura sugerida (abaixo) e conectá-lo ao workspace (Git folders / Repos).
- [ ] Configurar os **secrets** (Databricks Secrets ou variáveis de ambiente). **Nunca** commitar tokens, senhas ou chaves.

### Estrutura sugerida do repositório

```
passos-magicos-mlops/
├── README.md
├── notebooks/
│   ├── 01_data_quality_and_features
│   ├── 02_train_and_evaluate
│   └── 03_register_and_inference
├── src/
│   ├── data.py
│   ├── features.py
│   ├── train.py
│   └── predict.py
├── tests/
│   └── test_input_validation.py
├── docs/
│   ├── architecture.md
│   ├── model_card.md
│   └── monitoring_plan.md
└── requirements.txt
```

---

## Etapa 1 — Entender os dados e definir o problema *(Requisito 1)*

- [ ] Baixar a base e o **dicionário de dados** do repositório da FIAP.
- [ ] Estudar os indicadores: **IAN, IDA, IEG, IAA, IPS, IPP, IPV, INDE**, além de **ano** e **fase**.
- [ ] Fazer a análise exploratória (EDA): distribuições, correlações, evolução por ano e por fase, trajetória dos estudantes.
- [ ] Definir e documentar:
  - [ ] **Objetivo** do modelo
  - [ ] **Variável-alvo**. A recomendação inicial é um alvo ligado ao **ponto de virada (IPV)** ou à necessidade de **acompanhamento adicional**, *somente se* houver definição operacional, rótulo observável e exemplos suficientes
  - [ ] **População** e **unidade de análise** (ex.: estudante por ano)
  - [ ] **Momento da previsão**: quando a ONG geraria a previsão
  - [ ] **Hipótese de uso**: como a previsão ajudaria a equipe pedagógica
  - [ ] **Limitações** do dataset
- [ ] Se não existir um alvo defensável, justificar e propor uma **alternativa supervisionada viável** ou uma **priorização não preditiva**.

> ⚠️ **Regras:**
> - Não inventar rótulos.
> - Não tratar correlação como causalidade.
> - **Não usar variáveis que só seriam conhecidas depois do momento da previsão** (leakage).
> - Não usar dados sensíveis ou identificadores diretos como atalho preditivo.

---

## Etapa 2 — Camada de dados e qualidade *(Requisito 2)*

Notebook: `notebooks/01_data_quality_and_features` · Código: `src/data.py`

- [ ] Ingerir a base original em uma **tabela Delta bruta** (ex.: `bronze`/`raw`).
- [ ] Implementar e registrar as verificações de qualidade:
  - [ ] Tipos de dados
  - [ ] Nulos (contagem e % por coluna)
  - [ ] Duplicidades
  - [ ] Faixas plausíveis (ex.: notas e indicadores dentro do intervalo esperado)
  - [ ] Inconsistências entre anos e fases
  - [ ] **Distribuição do alvo** (desbalanceamento?)
  - [ ] Representatividade (por ano, por fase)
- [ ] Gravar os dados tratados em uma **tabela Delta preparada** (ex.: `silver`), separada da bruta.
- [ ] Documentar cada transformação aplicada.
- [ ] Guardar as evidências das validações (saídas do notebook, tabela de resultados, prints).

---

## Etapa 3 — Feature engineering

Notebook: `notebooks/01_data_quality_and_features` · Código: `src/features.py`

- [ ] Criar transformações **reproduzíveis**, de preferência num `Pipeline` do scikit-learn ou equivalente.
- [ ] Tratar nulos e aplicar codificação ou escala quando necessário.
- [ ] Ajustar os transformadores **apenas no treino**, para evitar vazamento de informação.
- [ ] Conferir se cada feature estaria disponível **no momento da previsão**.
- [ ] Remover identificadores diretos e dados sensíveis.
- [ ] Salvar a tabela de features (ex.: `gold`/`features`).

---

## Etapa 4 — Treino, baseline e avaliação *(Requisito 3)*

Notebook: `notebooks/02_train_and_evaluate` · Código: `src/train.py`

- [ ] Definir a **estratégia de validação** respeitando a estrutura dos dados:
  - [ ] Separação **temporal** (treinar em anos anteriores e testar no ano seguinte) e/ou **por estudante** (o mesmo aluno nunca aparece em treino e teste ao mesmo tempo)
  - [ ] Conjuntos de treino, validação e teste
- [ ] Treinar um **baseline simples**, como classe majoritária, regra baseada em um indicador ou regressão logística simples.
- [ ] Treinar **pelo menos um modelo candidato**, compatível com o tipo e o volume dos dados (ex.: Random Forest, Gradient Boosting, XGBoost/LightGBM).
- [ ] Escolher e **justificar** a métrica principal e as complementares:
  - Classificação: precision, recall, F1, ROC-AUC, **PR-AUC** (se houver desbalanceamento)
  - Regressão: MAE, RMSE e análise de resíduos
- [ ] Fazer **análise de erros**: matriz de confusão e casos errados mais relevantes.
- [ ] Verificar a **calibração** das probabilidades, quando fizer sentido.
- [ ] Comparar o desempenho entre segmentos (fase, ano) **somente** quando houver base e justificativa.
- [ ] Ao escolher um **threshold**, explicar o impacto de falsos positivos (aluno sinalizado sem necessidade) e de falsos negativos (aluno que precisava de apoio e não foi sinalizado).
- [ ] Verificar se não há resultados otimistas demais, que podem indicar leakage.

---

## Etapa 5 — Rastreamento com MLflow *(Requisito 4)*

- [ ] Criar um experimento MLflow no workspace.
- [ ] Registrar em cada run (baseline e candidatos):
  - [ ] **Parâmetros** (hiperparâmetros, features usadas, split, seed)
  - [ ] **Métricas** (principal e complementares, em validação e teste)
  - [ ] **Artefatos** (matriz de confusão, curvas ROC/PR, importância de features, relatório de qualidade)
  - [ ] **Modelo** com **assinatura** (`infer_signature`) e `input_example`
  - [ ] Versão do código (commit do Git) e versão dos dados (tabela/versão Delta)
- [ ] Garantir que dá para identificar **qual run originou o modelo escolhido**.
- [ ] Tirar prints/links da tela de comparação de runs.

---

## Etapa 6 — Quality gate *(Requisito 6)*

> Os critérios precisam ser definidos **antes** de olhar o resultado final.
> Não basta escolher o modelo de maior métrica por conveniência.

- [ ] Escrever os critérios de aprovação. Exemplo:
  - Métrica principal do candidato ≥ baseline + X
  - Recall mínimo de Y na classe de interesse
  - Nenhuma degradação relevante em segmentos importantes
  - Testes de validação de entrada passando
- [ ] Implementar o gate em código: comparar candidato × baseline e **aprovar ou rejeitar automaticamente**.
- [ ] Documentar o resultado e a justificativa da promoção (ou rejeição).

---

## Etapa 7 — Registro e versionamento *(Requisito 5)*

Notebook: `notebooks/03_register_and_inference`

- [ ] Registrar o modelo aprovado no **Unity Catalog** (`catalog.schema.modelo`) ou no **Model Registry** disponível.
- [ ] Marcar a versão aprovada com alias/tag (ex.: `champion`).
- [ ] Documentar: **nome**, **versão**, **assinatura/esquema de entrada e saída** e o run de origem.
- [ ] Tirar print da tela do modelo registrado.

---

## Etapa 8 — Deploy e inferência *(Requisito 7)*

Código: `src/predict.py`

- [ ] Implantar a versão aprovada:
  - **Opção A (preferencial):** endpoint REST de **Model Serving**
  - **Opção B (se Model Serving não estiver disponível):** alternativa documentada, como inferência em lote via notebook/job, `mlflow.pyfunc.load_model` ou UDF Spark. **Não afirmar que houve deploy em endpoint.**
- [ ] Demonstrar **pelo menos uma inferência com entrada válida** e saída interpretável.
- [ ] Demonstrar o **tratamento de entrada inválida** (campo faltando, tipo errado, valor fora da faixa), com mensagem de erro clara.
- [ ] Criar `tests/test_input_validation.py` com testes automatizados dessa validação.

---

## Etapa 9 — Cliente de consumo *(Requisito 8)*

- [ ] Criar um cliente simples (notebook, script Python ou interface leve como Streamlit/Gradio) que:
  - [ ] Envie dados ao modelo implantado
  - [ ] Mostre a previsão com explicação (ex.: probabilidade e principais fatores)
  - [ ] Deixe claro que o resultado é um **sinal de apoio**, não uma decisão definitiva
- [ ] Ler o token de um secret ou variável de ambiente, **nunca** fixo no código.
- [ ] Usar dados **agregados ou sintéticos** na demonstração, sempre que possível.

---

## Etapa 10 — Monitoramento e governança *(Requisito 9)*

Documento: `docs/monitoring_plan.md`

- [ ] Registrar as previsões e informações de execução (ex.: tabela Delta de logs ou inference tables do Model Serving).
- [ ] Definir as **métricas operacionais**: latência, taxa de erro, volume de requisições.
- [ ] Definir as **métricas de qualidade**: desempenho quando os rótulos reais chegarem.
- [ ] Definir a estratégia de **drift**: comparar a distribuição das features e das previsões com o treino (PSI, KS etc.) e os limites de alerta.
- [ ] Definir quando **reavaliar ou retreinar** o modelo.
- [ ] Documentar **limites de uso**, **privacidade**, **segurança** e **vieses** conhecidos.

---

## Etapa 11 — Reprodutibilidade e documentação *(Requisito 10)*

- [ ] Organizar o código no GitHub conforme a estrutura sugerida.
- [ ] Criar o `requirements.txt` com versões fixas.
- [ ] Escrever no README do projeto as instruções para reproduzir tudo do zero.
- [ ] `docs/architecture.md`: diagrama e descrição da arquitetura.
- [ ] `docs/model_card.md`: objetivo, dados, métricas, limitações, uso responsável.
- [ ] `docs/monitoring_plan.md`: plano da Etapa 10.
- [ ] Conferir que não há **credenciais, tokens nem dados pessoais identificáveis** no repositório.

---

## Etapa 12 — Relatório, vídeo e entrega final

- [ ] **Relatório técnico / apresentação (PPT ou PDF)** com: problema, arquitetura, escolhas técnicas, avaliação, deploy, riscos e próximos passos.
- [ ] **Vídeo de até 5 minutos**, com pelo menos uma pessoa do grupo, mostrando no Databricks:
  - [ ] Execução do pipeline
  - [ ] Experimentos no MLflow
  - [ ] Modelo registrado
  - [ ] Uma inferência no ambiente implantado
- [ ] Montar o **arquivo TXT de entrega** com links e evidências de cada item (sem credenciais):

| # | Entregável | Evidência |
|---|---|---|
| 01 | Repositório GitHub | Código de preparação, features, treino, avaliação, registro/deploy, testes e README |
| 02 | Pipeline de dados e features | Notebook/código, tabelas usadas, evidências de qualidade |
| 03 | Experimentos MLflow | Link ou prints dos runs comparando baseline e candidatos |
| 04 | Modelo registrado | Print do modelo e da versão escolhida, com assinatura |
| 05 | Quality gate | Critérios, resultado da comparação, justificativa |
| 06 | Deploy e inferência | Link do endpoint ou demonstração da alternativa, com entrada e saída reais |
| 07 | Cliente de consumo | Notebook, script ou interface que consome e explica a previsão |
| 08 | Monitoramento e governança | Plano de qualidade, drift, logs, segurança, privacidade, limitações |
| 09 | Relatório técnico | PPT ou PDF |
| 10 | Vídeo demonstrativo | Link do vídeo (até 5 min) |

---

## Critérios de avaliação

| Critério | Peso | O que será avaliado |
|---|---|---|
| Problema, dados e desenho de validação | 15% | Alvo defensável, qualidade dos dados, prevenção de leakage, estratégia de validação |
| Modelagem e avaliação | 20% | Baseline, comparação de candidatos, métricas apropriadas, análise de erros |
| MLflow, registro e versionamento | 15% | Rastreabilidade, artefatos, registro, identificação inequívoca da versão |
| **Deploy e consumo do modelo** | **25%** | Modelo disponibilizado, inferência demonstrada, validação de entradas, clareza do consumo |
| MLOps, monitoramento e reprodutibilidade | 15% | Quality gate, testes, documentação, plano de monitoramento, reprodução |
| Impacto, comunicação e uso responsável | 10% | Utilidade para a ONG, explicabilidade, limites de interpretação, apresentação |

---

## Perguntas que guiam a investigação

Use como checklist final: cada pergunta precisa ter resposta documentada.

1. **Alvo:** o resultado é observável, está bem definido no dicionário e tem exemplos suficientes?
2. **Momento da previsão:** todas as features estariam disponíveis naquele momento?
3. **Qualidade:** quais problemas de nulos, duplicidade, inconsistência, escala ou representatividade foram tratados?
4. **Baseline:** qual é o desempenho da abordagem simples? Quais candidatos fazem sentido?
5. **Avaliação:** as métricas combinam com o problema? A métrica agregada esconde erros relevantes?
6. **Generalização:** a validação respeita a estrutura temporal ou por estudante? Há risco de leakage?
7. **Rastreabilidade:** dá para recuperar parâmetros, métricas, artefatos, versão do código e do modelo?
8. **Deploy:** como outro sistema envia entradas e recebe previsões? Como são tratados erros?
9. **Monitoramento:** que sinais indicam drift, degradação ou necessidade de reavaliação?
10. **Uso responsável:** como comunicar a incerteza e evitar uso isolado da previsão?

---

## Limitações do ambiente

> Preencher na Etapa 0, depois de verificar o workspace.

| Recurso | Disponível? | Alternativa adotada |
|---|---|---|
| Unity Catalog | | |
| Model Registry | | |
| Model Serving | | |
| Jobs agendados | | |
| Compute serverless | | |
