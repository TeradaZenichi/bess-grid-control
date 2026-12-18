# Instruções para Claude · integração incremental dos contratos do BESS

## Antes de implementar, pergunte e aguarde

O primeiro bloco cobre os limites obrigatórios do contrato C em J1 (C0–C5). O segundo prepara a negociação do contrato D para J3 (P0–P6). **Antes de cada etapa, inclusive C0 e P0, pergunte ao usuário quais detalhes deseja definir e aguarde a resposta e a autorização para executar a etapa.** A escolha da etapa, por si só, não autoriza edições.

1. Faça uma leitura do código, dos testes e das decisões já registradas. Se o usuário não indicou uma etapa, sugira a primeira pendente e pergunte por onde começar.
2. Resuma o que existe, o que falta e quais arquivos pretende alterar. Use a tabela abaixo para formular perguntas específicas sobre as decisões em aberto. Recomende uma opção e explique brevemente o efeito dela. Evite repetir perguntas já respondidas.
3. Pergunte se há outros requisitos e se pode implementar o escopo proposto. Encerre a resposta nesse ponto. Até receber autorização, não edite código, testes ou documentação.
4. Se a resposta esclarecer os detalhes e já autorizar a execução, prossiga sem pedir nova confirmação. A autorização vale apenas para a etapa discutida. Se surgir uma decisão que mude o escopo, consulte o usuário antes de avançar.

| Etapa | Pergunta sugerida para a discussão |
|---|---|
| C0 | A auditoria deve cobrir o MPC nomeado, o MPC em lote e o residual? Quais lacunas justificam novos testes? |
| C1 | Mantemos as distribuições do piloto B4? Quais sementes e agendas devem ser salvas? |
| C2 | Quais políticas e janelas curtas vamos usar para validar os avisos e o isolamento entre pistas? |
| C3 | Qual tolerância em kW define violação e por quanto tempo acompanhamos a recuperação? |
| C4 | Quais checkpoints, estados iniciais e agendas entram no ensaio pareado? Que resultado justificaria C5? |
| C5 | Os resultados de C4 justificam treinar com limites? Qual perda autônoma é aceitável? A autorização inclui executar o piloto? |
| P0 | Quais parcelas do custo devem ficar disponíveis para consulta e quais ficam apenas nos testes? |
| P1a | O MPC deve buscar o centro do alvo ou pode escolher qualquer potência dentro da tolerância? |
| P1b | Qual prazo e qual tolerância de energia definem a recuperação? Como tratar uma oferta que ultrapassa o horizonte? |
| P2 | Quem paga a energia de T4 e qual margem deve entrar no preço pedido pelo BESS? |
| P3 | Quando uma oferta vence e em quais situações o BESS deve fazer uma contraproposta? |
| P4a | Se um novo limite C impedir uma entrega aceita, como priorizar os compromissos restantes? |
| P4b | Quais cenários de previsão e qual política residual congelada devem validar a oferta? |
| P5 | Como remunerar entregas parciais e tratar desvios causados por um novo limite C? |
| P6 | Quais cenários, métricas e tolerâncias determinam a aprovação da integração? |

## Como iniciar uma sessão

Copie o pedido abaixo e substitua C0 pelo identificador desejado. Use uma sessão por incremento quando quiser revisar o diff entre entregas.

> Leia CLAUDE.md e docs/claude-bess-contracts.md. Vamos discutir C0. Confira o código e os testes, apresente sua proposta e pergunte quais detalhes precisamos definir. Aguarde minha resposta e autorização antes de editar qualquer arquivo. Depois de autorizado, execute somente C0, rode os testes e revise o diff. Pare antes da próxima etapa e não faça commit.

Para revisar uma entrega sem modificá-la, use este pedido.

> Revise somente C0 segundo docs/claude-bess-contracts.md. Não edite arquivos. Confira o código, as equações e os testes. Aponte regressões ou critérios não atendidos com arquivo e linha. Diferencie problemas encontrados de hipóteses ainda sem teste.

## Execução após autorização

Em J1, avalie o BESS trifásico com limites temporários e preserve a operação autônoma sem mensagens. Em P0–P6, o comprador é simulado e o primeiro produto é uma trajetória de potência ativa total no terminal CA.

1. Leia as regras locais e rode `git status --short`. Identifique alterações anteriores, inclusive arquivos novos. Preserve-as. Não apague arquivos, faça commit, push ou tag.
2. Para C0–C5, leia o [protocolo B4](papers/j1-bess.md#b4--piloto-com-restrições-aleatórias). Para P0–P6, leia a [especificação matemática](bess-contract-implementation.md) e o [plano e referências](bess-operator.md). Consulte o [contrato](hierarchical-control.md) e a [notação](notation.md) conforme necessário. Confira as assinaturas reais antes de editar. Se a etapa já estiver pronta, verifique os critérios e corrija apenas lacunas comprovadas.
3. Explique brevemente o que vai mudar. Faça o menor diff legível possível. Use comentários e docstrings curtos em inglês. Evite parsers, dependências, refatorações gerais e verificações redundantes. Mantenha validações de viabilidade, validade temporal e integridade dos compromissos.
4. Registre o comportamento atual em um teste de regressão. Para uma capacidade nova, mostre que o teste correspondente falha pelo motivo esperado antes da correção. Use casos pequenos e determinísticos. Não relaxe tolerâncias para passar nos testes.
5. Execute somente a etapa indicada e seus testes. Se faltar uma dependência de etapa anterior, identifique o ponto exato e o impacto. Não implemente silenciosamente outra etapa. Sempre que possível, conclua as partes independentes.
6. Rode a suíte completa ao final, revise as alterações inclusive em arquivos novos e responda em português. Não inicie Optuna ou simulação anual. Execute treino apenas em C5 com autorização explícita para o piloto.

## Invariantes de todas as etapas

- Sem negociação, manter a API de `plan()`, a operação do MPC, as observações do SAC residual e o comportamento de C. Não adicionar sinais de emissões aos dispositivos.
- P positivo carrega e Q positivo injeta. Usar kW, kvar, kWh e CHF. Converter pu apenas na fronteira do ambiente. Usar o passo do caso e janelas com fim exclusivo.
- C é um limite obrigatório que admite zero. D é uma trajetória aceita. Não usar `set_limits()` para impor descarga obrigatória. Não confundir `limits_ack` com aceite de serviço.
- Uma cotação não muda o estado real, o histórico de previsão, a política ou as reservas. Usar apenas informação disponível na decisão. Uma oferta ainda não é um compromisso.
- Separar diagnóstico privado, mensagem pública I2 e dados do avaliador. O custo de T4 representa o interesse do proprietário somente se ele pagar essa conta.

## Sequência de entregas

Cada identificador é um pedido independente. Revise a entrega anterior antes de propor a próxima. C5 é opcional e não bloqueia P0.

### C0 · Auditar o contrato C existente

**Já implementado**

- [BaseController](../controllers/base.py) fornece `status()` e `report()`. O relatório usa a execução por fase.
- [PowerLimits](../controllers/mpc/node_cost.py) recebe janelas por ID em `set_limits()`, retorna `limits_ack` com estado `scheduled`, `applied`, `expired` ou `invalid`, intersecta faixas simultâneas e limpa as janelas com `set_limits(None)`. O MPC nomeado e o [EconomicMPC](../controllers/mpc/grid.py) aplicam os limites no horizonte.
- O [coletor residual](../controllers/residual_sac/collector.py) já guarda a base por pista. A parametrização radial preserva P total por construção. Confira a execução física separadamente.
- [test_controller_messages.py](../tests/test_controller_messages.py) já cobre mensagens, sobreposição e uma sequência de três passos. [test_dispatch_metrics.py](../tests/test_dispatch_metrics.py) cobre o despacho.

**Falta verificar** a cobertura de cada caminho. Monte uma tabela com comportamento, teste e resultado. Confira ausência de mensagem, faixa nominal, substituição por ID, interseção, fim exclusivo, limpeza e continuidade do SoC. Compare P base, comando e execução nos limites de SoC e com saturação por fase. Registre falhas com arquivo e linha. Acrescente apenas testes autorizados para lacunas reais. Não recrie o protocolo.

### C1 · Gerar agendas reproduzíveis

**Já existe** o formato das janelas explícitas. **Falta** gerar e salvar agendas sem alterar o despacho. Use as distribuições completas de B4 como proposta inicial em [config.json](../controllers/residual_sac/config.json), com `random_limits.enabled` desativado por padrão.

- Sorteie 50% dos episódios com eventos. Neles, sorteie de um a três eventos por dia, sem sobreposição, com duração de 15 minutos a 4 horas e aviso imediato, 1 h ou 4 h antes. Respeite os limites do dia e do episódio.
- Limite carga, descarga, ambas ou bloqueie P líquido conforme B4. Use as potências nominais de cada sentido. Registre ID, pista, episódio, aviso, início e fim em UTC, passo e faixa em kW.
- Use um gerador independente por semente, episódio, repetição e pista. Separe as agendas de treino das de avaliação. Teste reprodução exata, duração, ausência de sobreposição e inclusão de zero. Com o recurso desligado, preserve a sequência aleatória do treino.

### C2 · Entregar avisos durante a avaliação

O [compare_grid](../tools/compare_grid.py) já expõe `act.set_limits` no residual. Falta entregar as mensagens ao MPC econômico e ao residual antes do replanejamento, somente a partir do aviso. Passe o instante real em `now`. Entregue avisos anteriores ao episódio no primeiro passo. Permita antecipação após o aviso.

Isole as janelas por pista e episódio, inclusive quando o MPC é compartilhado. Preserve SoC e histórico de T4 durante ativação e expiração. Teste duas pistas no mesmo instante com limites diferentes, reinício sem resíduos e ações idênticas antes de um aviso futuro. Sem mensagem ou com faixa nominal, reproduza a referência autônoma.

### C3 · Medir atendimento e recuperação

Reutilize `dispatch_step()` em [compare_grid.py](../tools/compare_grid.py). Falta medir C pela soma das potências **executadas no terminal CA do BESS**. A medição de T4 serve para a fatura. Para a interseção ativa, use `desvio_kw = max(p_min_kw - p_exec_kw, p_exec_kw - p_max_kw, 0)`.

Registre exposição, passos acima da tolerância, duração, pior desvio e energia fora da faixa (`sum(desvio_kw) * dt_h`). Separe antecipação, janela ativa e recuperação. Para medir o efeito do limite, recalcule o primeiro despacho sem C com o mesmo SoC e previsão, sem alterar o estado real. Compare SoC, perdas, desgaste, custo, VUF e tensão com a trajetória autônoma.

Teste os dois sentidos e janelas sobrepostas sem dupla contagem. Um excesso de 2 kW em um passo de 15 min soma 0,5 kWh. Com faixa [0, 0], permita redistribuição por fase e Q fisicamente viáveis.

### C4 · Executar B4 com pesos congelados

Falta comparar o MPC econômico e a política residual autônoma A sob três condições pareadas — sem mensagem, faixa nominal e agendas restritivas fixas. Use os mesmos pesos por política, condições iniciais, perfis, tarifas e entradas de previsão em cada par. Varie horário, duração, sentido, intensidade e SoC inicial. Inclua saturação por fase e recuperação após expiração.

Salve sementes, agendas, configurações, checkpoints e métricas de C3. Faça uma única liquidação terminal por trajetória. Verifique equivalência da faixa nominal e investigue violações físicas ou de comunicação antes de atribuir perdas ao aprendizado. Relate o desempenho sob limites separadamente do autônomo e justifique se vale propor C5.

### C5 · Treinar com restrições aleatórias (opcional)

Se C4 justificar o piloto, conecte o gerador de C1 ao reinício das pistas de treino no [coletor residual](../controllers/residual_sac/collector.py). Reutilize a entrega causal de C2. Isole treino e validação mesmo quando compartilham o MPC. Mantenha as observações atuais do SAC. Teste que desativar o sorteio reproduz A e que trocar a agenda de treino não altera a validação de uma política congelada.

Com autorização para treinar, compare A com B (treino misto). Pareie sementes, arquitetura, episódios e orçamento de tensão. Calibre a exposição apenas no treino. Selecione ambas pelo mesmo critério autônomo e avalie com pesos congelados nas mesmas agendas independentes de C4. Reporte ganho sob limites e eventual perda autônoma. Sem autorização para o treino, encerre após os testes e registre o piloto como pendente.

### P0 · Consultar o custo do MPC

**Arquivo principal:** [node_cost.py](../controllers/mpc/node_cost.py). Verifique também o consumidor [EconomicMPC](../controllers/mpc/grid.py).

- Extraia uma função interna que resolva o LP uma única vez e exponha resultado, viabilidade, motivo, trajetórias e parcelas do custo. Preserve o retorno de `plan()` para casos viáveis. Não duplique a montagem do LP.
- Confira o estado de `linprog` antes de acessar a solução. Diferencie inviabilidade de erro numérico. Não invente uma trajetória para falhas.
- Compare energia, desgaste por ciclo, desgaste por calendário e valor terminal com o objetivo do solver. Calcule pelo menos um caso de teste manualmente, sem usar a função testada para gerar o resultado esperado.
- **Aceite:** reproduzir a referência sem D, com e sem C. Verificar a soma das parcelas e um resultado inviável. Não criar ofertas nem alterar o ator.

### P1a · Restrições de trajetória

Acrescente ao LP uma entrada opcional para alvos absolutos e tolerâncias por passo. Imponha as duas desigualdades sobre carga menos descarga, mantendo C e a dinâmica de energia. Teste alvo −20 kW com tolerância 0,5 kW, janela parcial, ausência de D e incompatibilidade com C. A potência deve pertencer à faixa, sem exigir o centro exato.

### P1b · Cotação privada e recuperação

Crie `controllers/mpc/flexibility.py` se ainda necessário. Compare a referência congelada e a opção sob o mesmo estado e horizonte. Converta reduções relativas uma única vez. Calcule custo incremental e recuperação. Teste custo zero para a referência, energia insuficiente, prazo fora do horizonte e duas consultas sem mutação. Identifique a cotação do LP como preliminar até P4b.

### P2 · Oferta pública I2

Implemente `offer()` com campos permitidos explicitamente. Use preço mínimo igual à parte positiva do custo incremental e margem inicial zero. Preserve custos negativos no registro privado. Teste chaves públicas, validade da oferta e ausência de SoC, custos internos e mensagens do solver. Ainda não habilite contratação real.

### P3 · Resposta e reserva

Implemente `respond(request)` com aceite, recusa e contraproposta. Use dados sintéticos de opções verificadas nos testes até P4b. Distingua consulta sem preço de oferta gratuita. Teste piso de 4 CHF com propostas de 3,99 e 4 CHF, pedido duplicado, validade expirada e conflitos energéticos entre janelas distintas. Uma repetição não pode reservar capacidade novamente.

### P4a · Execução no MPC

Encaminhe compromissos confirmados em `NodeCostMPC.act()` e `EconomicMPC.act()`. Use compromissos injetados em teste. Verifique ativação, expiração, replanejamento, conflito com novo C e retomada autônoma. Preserve obrigações futuras compatíveis. Isole reservas por episódio e pista quando necessário.

### P4b · Triagem física com o residual

Confira [radial e dispatch](../controllers/residual_sac/collector.py) e [BESS.operate](../torch_environment/powerflow_torch_environment/elements.py). Simule referência e opção com previsões causais e política congelada em estados isolados. Inclua as perdas efetivas sem dupla cobrança. Compare o total executado com o contratado durante toda a janela e a recuperação. Teste duas pistas no mesmo instante com compromissos diferentes. Recuse ou recote perfis inviáveis. Não mude o submódulo para acomodar a negociação.

### P5 · Relatório e liquidação

Preserve [report()](../controllers/base.py). Gere o relatório público por pedido e separe saturação, violação de C e erro de D. O comprador simulado calcula o pagamento e o BESS reconcilia em `settle_service()`. Não reutilize o ajuste terminal `settlement()` do SAC. Teste leitura ausente, liquidação repetida, entrega parcial e saldo realizado negativo.

### P6 · Comprador simulado

Integre a sequência de oferta, seleção, confirmação, execução, medição e liquidação em `tests/test_bess_flexibility.py`. Reproduza o exemplo P6 da especificação com dados sintéticos. Depois compare MPC puro e MPC com residual em janela curta com referência calculada. Registre erro máximo, desvio em kWh, SoC final, custo e tempo de cotação. Informe se a política usada é treinada ou uma ação de teste. Não atribua resultados de uma ação sintética ao SAC treinado.

## Verificação e encerramento

Use a raiz do projeto e o ambiente virtual local. O primeiro comando verifica os contratos e o despacho existentes. Rode também os testes novos da etapa.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_controller_messages tests.test_dispatch_metrics
.\.venv\Scripts\python.exe -m unittest discover -s tests
git diff --check
git status --short
```

Entregue um resumo curto com o identificador, arquivos alterados, mudança observável, testes executados e resultados, critérios pendentes e próxima etapa sugerida. Separe falhas preexistentes das introduzidas. Não marque uma etapa como verificada se o teste correspondente não foi executado. Encerre sem iniciar a próxima.
