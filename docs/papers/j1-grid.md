# J1 · Objetivos, controladores e sementes

Plano de B1–B3 do [artigo do BESS](j1-bess.md). A pergunta principal é quanto excesso de VUF conseguimos evitar, dentro do orçamento de tensão, e quanto isso custa ao titular de T4. Usar o caso `5bus_v3`. Os [resultados anteriores](../grid-baselines.md#results) são pilotos em `5bus_v2`. Os atores antigos de seis ações precisam de novo treino para a saída radial de cinco dimensões.

## 1. O que medir em todas as execuções

| Termo | Medida a minimizar | Unidade |
|---|---|---|
| E · Economia | Compra menos receita de exportação no medidor de T4, desgaste e ajuste terminal aplicado uma vez | CHF |
| V · Tensão | Soma dos desvios além de 0,95–1,05 pu em cada ponto de fase, integrada no tempo | pu·h |
| U · Desequilíbrio | Soma do excesso de VUF acima de 2% nas barras trifásicas, integrada no tempo | %·h |
| O · Sobrecarga | Integral do excesso de carregamento da fase mais carregada de T4 acima de 1 pu | pu·h |

Para cada controlador e semente, registrar também energia e desgaste separadamente, perdas no inversor, saturação, diferença entre P total da base e executado, piores violações e duração. Usar a execução física. Não somar as perdas novamente à conta já apurada no medidor.

O custo incremental é a diferença de E frente ao MPC econômico nas mesmas condições. Reportar também a economia frente ao BESS ocioso. Na avaliação cruzada, cada linha da matriz abaixo produz **todas** as colunas E, V, U e O, mesmo quando o controlador só otimiza uma delas.

## 2. Matriz de experimentos

Cada combinação de método e objetivo é uma configuração. A coluna de objetivo indica a finalidade da estratégia. Uma regra pode atuar sobre um indicador indireto, como a diferença de potência entre fases para reduzir U.

| Ensaio | Objetivo | Controladores | Papel e estado |
|---|---|---|---|
| B1 | Referência | `idle` | Sem atuação, obrigatório |
| B1 | E | `mpc`, SAC econômico | Comparação principal. Regra tarifária opcional a implementar |
| B1 | E | `mpc_perfect` | Previsão perfeita, apresentar separadamente |
| B2 | V, U, O isolados | `volt_var_watt`, `phase_balance`, `peak_shaving`, respectivamente | Regras existentes. Peak shaving usa P total e pode deixar uma fase sobrecarregada |
| B2 | V, U, O isolados | SAC direto por serviço | Exploratório. Há especialista U. Verificar ou adaptar V e O antes do piloto |
| B2 | E+V | `mpc+volt_var_watt`, `edge_voltage` | Comparar regra e otimização por fase |
| B2 | E+U | `mpc+phase_balance`, `edge_unbalance`, residual livre | Comparação central do ganho da política aprendida |
| B2 | E+O | `edge_overload` | Diagnóstico de sobrecarga. O residual preserva P total e só pode redistribuir o esforço entre fases e atuar em Q |
| B2/B3 | E+U+V | Residual com penalidade fixa, residual CMDP, Edge MPC com pesos U e V | Comparação central. As duas variantes residuais existem. Falta expor a combinação exata no seletor do Edge |
| B2 | E+V+U+O | `edge_all` | Referência multiobjetivo existente. Inclui O e por isso responde a uma pergunta diferente de E+U+V |

O [seletor de políticas](../../tools/compare_grid.py) mantém E nos especialistas Edge. Para testar V, U ou O isoladamente no Edge seria preciso separar os custos econômicos no modelo. Reservar essa extensão, outras combinações de SAC e o Grid MPC com telemetria interna ou previsão perfeita para hipóteses adicionais. Não exigir as 15 combinações para concluir J1.

### Como interpretar os custos combinados

- **Edge MPC.** A [configuração atual](../../controllers/mpc/config.json) usa pesos de 1.000 para V, 100 para U e 1.000 para O em CHF por unidade integrada. Conferir os termos aproximados do [modelo linear](../../controllers/mpc/grid.py) contra as métricas físicas. Os pesos são experimentais, sem interpretação de tarifa contratada.
- **MPC + regra ou residual.** O MPC escolhe P total por economia. A correção atua em P e Q por fase. A regra pode sofrer cortes no ambiente. O residual radial preserva P total por construção, mas as perdas alteram o SoC e o custo futuro.
- **B3.** Comparar MPC sem correção, MPC com balanceamento, residual livre, penalidade fixa e CMDP. O residual livre considera excesso de VUF, desgaste e perdas adicionais. A variante fixa penaliza V com peso constante. O CMDP adapta o multiplicador para limitar V médio por passo ativo. O [orçamento vigente](../../controllers/residual_sac/config.json) é 9,835171 pu·h em 26.976 passos de treino do MPC, cerca de 0,000364590 pu·h/passo. Recalcular se mudar o caso ou o modelo físico, antes de selecionar políticas.

Na tabela cruzada, destacar o menor valor por coluna entre participantes com informação comparável. Para a pergunta central, identificar quem atende ao orçamento médio de V e mostrar a fronteira entre custo incremental e U. Se ninguém atender, publicar os desvios. Uma soma ponderada única pode ocultar violações.

## 3. Sementes e sequência proposta

| Grupo | Piloto ou validação inicial | Comparação final |
|---|---|---|
| Ocioso, regras e MPC sem aprendizado | Uma execução por configuração e cenário | Uma trajetória por configuração, sem replicar resultados determinísticos |
| SAC econômico | 42, 43, 44 | 42, 43, 44, 45, 46 |
| SAC direto por serviço | 42 para conferir a formulação | Cinco sementes se entrar nas conclusões comparativas |
| Residual livre, fixo e CMDP | 42 para verificar a execução de cada variante | 42, 43, 44, 45, 46 para cada variante, 15 treinos finais |
| Edge MPC | Estimador atual com semente 0 | Se participar como método aprendido, treinar cinco estimadores com 42–46 e reutilizar cada um em todos os objetivos Edge |

Os números são uma proposta de execução. [run_seeds.py](../../tests/run_seeds.py) hoje usa 42–44 para o SAC comum. O [EdgeEstimator](../../controllers/mpc/grid.py) fixa 0 e reutiliza um arquivo por BESS. Antes de variar sementes, separar caches por caso, partição, configuração e semente. Repetir a otimização com a mesma rede não mede variabilidade de treino.

1. Treinar nos blocos de 2023. Validar nas 12 semanas reservadas, com as mesmas janelas, condições iniciais, tarifas e critérios de liquidação. Conferir previamente a informação de cada método.
2. Em B3, igualar arquitetura, observações, episódios e orçamento de busca entre variantes aprendidas. Separar a busca de hiperparâmetros dos treinos finais. Selecionar por validação e congelar configurações, pesos, participantes e critérios antes do teste.
3. Executar 2024 em trajetória contínua no Torch para B1, B3 e referências selecionadas de B2. Registrar o uso anterior de 2024 nos pilotos. Reportar cada semente, média, desvio padrão e diferenças pareadas entre variantes. Os passos de 15 minutos não são réplicas independentes.

## 4. Edge MPC e acesso à informação

O Edge e o SAC residual usam medições da barra do BESS e de T4. A referência angular é a fase A local. O Edge reconstrói o ângulo da corrente com a tensão e P/Q do medidor e usa o módulo do carregamento.

- **Treino.** A MLP usa alvos internos simulados e o MPC usa sensibilidades calculadas no treino. O SAC usa a rede simulada para calcular recompensas. Declarar a dependência do modelo físico e do acesso ao medidor de T4.
- **Operação.** O Edge usa amostras anteriores à ação nos atrasos 1, 2 e 5, limitadas à janela. A previsão elétrica começa com a estimativa atual. A previsão econômica comum mantém o histórico causal de demanda. Usar janelas paralelas disjuntas, pois o Edge indexa o histórico pelo instante.
- **Verificação.** Os [testes de causalidade](../../tests/test_forecast_causality.py) cobrem atrasos, inicialização, rotação angular, tensões ocultas e observações do residual. Em uma verificação adicional no 5bus_v3, alterar tensões internas, referência angular e dados futuros com pesos fixos preservou os comandos de ambos nos passos 0, 1000 e 35136. O ator residual foi inicializado sem treino. A segunda janela de validação do Edge combinado também reproduziu os seis primeiros comandos isoladamente e em lote com a primeira janela.

Para o artigo, repetir a verificação com os pesos finais. Os testes de invariância das ações com pesos congelados não verificam a separação dos dados durante o ajuste.

## 5. Auditoria da demanda de T4

**Resultado anterior à correção.** A série antiga somava as importações líquidas das barras. As perdas dos quatro cabos internos ficavam fora dessa soma. A tabela abaixo registra os resultados do cache v2.

No 5bus_v3, executar as 12 semanas de validação de 2023 em FP64, com 8.064 passos por condição. Comparar o BESS ocioso e um despacho sintético que alterna o sinal de P = (12, −5, 4) kW e Q = (6, −4, 5) kvar. Subtrair da importação no secundário a potência CA anterior antes da ação e a efetivamente executada após o passo. P positivo indica carga.

| Diferença absoluta em kW | Média | Máxima |
|---|---:|---:|
| Antes, ocioso versus `measured_load` | 0,01340 | 54,99580 |
| Antes, ativo reconstruído versus `measured_load` | 0,01984 | 54,98355 |
| Antes, ativo reconstruído versus ocioso na mesma janela | 0,00645 | 0,06980 |
| Depois, ativo reconstruído versus `node_load` | 0,30671 | 3,64007 |
| Depois, ativo reconstruído versus ocioso na mesma janela | 0,00380 | 0,05477 |
| Depois, ocioso menos soma das barras e perdas dos cabos na mesma janela | < 0,00001 | < 0,00001 |

O cache de 64 pistas reinicia a simulação em instantes diferentes das janelas de avaliação. Fora das oito fronteiras do cache nas semanas avaliadas, a leitura ociosa antes da ação coincide com `measured_load` à precisão numérica. Após a ação, a própria soma das barras na janela difere de `node_load` em até 3,738 kW. Com coeficientes fixos e após o primeiro dia de cada janela, substituir as entradas do estimador por medições reconstruídas altera a estimativa atual em média 0,282 kW e no máximo 24,521 kW. Esses valores medem diferenças de entrada e previsão, sem inferir alteração do despacho.

**Contaminação entre validação e treino.** Em `current_load`, 1.152 linhas de ajuste usam ao menos uma realização de validação nos atrasos de 1, 2, 4 ou 96 passos. Somar 1 kW apenas às realizações de validação, reajustar e avaliar os coeficientes nas entradas originais de treino altera a previsão em até 0,00438 kW. O efeito confirma dependência. O teste não encontrou uso direto da realização futura no despacho causal. O `mpc_perfect` é uma referência separada por definição.

### Protocolo corrigido (v3)

Liquidar a importação líquida trifásica em T4 com a tarifa de compra e a exportação com a de venda. A medição inclui as perdas internas. Somar desgaste e ajuste terminal separadamente. O coletor e o comparador substituem o custo agregado do simulador pelo custo medido. O SAC econômico mantém o potencial de energia e deixa de descontar a conta ociosa estimada, pois as perdas dependem da ação.

Cada pista inicia sem histórico. Antes da ação, subtrair da leitura o último P executado. Após o passo, registrar a importação de T4 menos o P executado naquele intervalo. A regressão usa apenas linhas de treino com todos os atrasos dentro do mesmo bloco. Na operação, preencher atrasos ausentes com a primeira leitura, usar os dias similares disponíveis e, na falta deles, repetir a última observação. O SAC recebe médias horárias da mesma previsão de 15 minutos usada pelo MPC. A simulação ociosa permanece para calibração, estudos offline e a referência perfeita.

Em `python -m tests.audit_t4`, nenhuma linha de ajuste usou atrasos da validação. Perturbar a demanda de validação em 1 kW não alterou o ajuste. Reinícios artificiais ainda aparecem na série offline, que deixou de alimentar o histórico de operação. Em duas janelas de seis passos, substituir os registros de validação e teste do cache de demanda por NaN preservou os comandos de SAC direto e residual com atores inicializados e congelados.

Na validação de 2023, `20261218_122415_validation_mpc_idle` registrou CHF 9.520,11 para a bateria ociosa e CHF 9.138,23 para o MPC. O excesso de tensão do MPC foi 3,276192 pu·h. Calibrar o orçamento do CMDP exclusivamente nos blocos de treino. Repetir os treinos e comparações com o protocolo novo antes de publicar resultados.
