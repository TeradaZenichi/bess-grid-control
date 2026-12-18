# J1 · Controlador local de uma bateria trifásica

Artigo de revista deste repositório · [Índice de publicações](README.md) · [Controladores](../controllers.md) · [Comparações de rede](../grid-baselines.md)

**Título provisório** — *An Autonomous Three-Phase Battery Energy Storage Controller for Unbalanced Distribution Networks Using Residual Reinforcement Learning*

**Pergunta.** Sem coordenador e com medições da bateria e do transformador, quanto desequilíbrio de tensão nas barras internas é possível reduzir sem exceder um orçamento de tensão e quanto custa oferecer esse serviço em relação ao MPC econômico?

**Decisão de escopo.** O BESS opera o ano inteiro por conta própria. O MPC econômico e a correção residual trabalham juntos a cada passo. A autonomia depende de medições locais e de T4, tarifa e previsões causais. Dispensa pedidos externos e telemetria das barras internas em operação.

O [contrato C + D](../hierarchical-control.md) orienta a integração futura. J1 testa separadamente a aplicação de limites opcionais (C). A negociação de serviços (D) começa em [J3](j3-node.md).

## Como escolher a metodologia

1. **Explorar objetivos isolados na validação.** Para economia, comparar ociosidade, MPC e SAC econômico (B1). Para tensão, desequilíbrio e sobrecarga, comparar regras e MPC específicos de cada objetivo. Testar SAC direto ou residual para um serviço adicional se houver uma hipótese clara de ganho. Registrar quais combinações foram avaliadas. Variar a arquitetura neural apenas para responder a uma pergunta específica, como o valor do histórico sob observação parcial.
2. **Conciliar economia e qualidade elétrica.** Em B2 e B3, a pergunta principal é se a redistribuição por fase reduz o excesso de VUF a custo aceitável dentro do orçamento médio de tensão. Comparar MPC com regras, residual livre, penalidade fixa e CMDP sob informações equivalentes. Fixar as escolhas antes do teste anual e publicar também os casos em que a regra vence.
3. **Verificar autonomia e integração.** Em B4, manter os pesos congelados e variar apenas os limites recebidos. B5 e B6 investigam mudanças nos vizinhos, transferência e validade física.

**Interesse do proprietário.** Estimar o custo de oportunidade do serviço pela diferença de custo entre o controlador avaliado e o MPC econômico com as mesmas previsões, limites e SoC inicial. Incluir energia, desgaste e ajuste terminal. Decompor a diferença para mostrar quem poderia se beneficiar. A conta é apurada em T4. Atribuí-la ao proprietário da bateria pressupõe que ele também paga essa conta. A repartição de benefícios entre titulares distintos fica para J3.

## 1. Hipóteses e contribuições a demonstrar

| Hipótese | Evidência necessária | Resultado que limita a conclusão |
|---|---|---|
| H1. A correção trifásica aprendida acrescenta valor ao MPC econômico | Reduzir excesso de VUF frente ao MPC com regra de balanceamento sob o mesmo conjunto de sensores. Reportar custo incremental, perdas e saturação | Se o ganho exigir informações do interior ou grande alteração da potência líquida, quantificar essa dependência |
| H2. O multiplicador adaptativo melhora o compromisso entre tensão e desequilíbrio | Comparar residual livre, penalidade fixa calibrada e CMDP sob o mesmo orçamento de experimentação | Se a penalidade fixa empatar, atribuir o ganho à correção residual e delimitar o benefício do CMDP |
| H3. A mesma política congelada respeita limites temporários de potência sem perder a continuidade da operação | Comparar a execução com e sem limites, inclusive após saturação e expiração | Se houver violações, delimitar o domínio validado e separar falhas do adaptador da perda de desempenho da política |
| H4. A política tolera mudanças nos recursos vizinhos | Congelar os pesos e variar recarga, geração e localização elétrica, separando transferência de novo treinamento | Publicar os cenários em que o agente perde desempenho e quais ajustes foram necessários |

A contribuição candidata combina separação entre gestão temporal e atuação por fase, observação limitada, restrição média explícita e operação autônoma contínua. A [redistribuição de potência em BESS](https://repository.tudelft.nl/record/uuid%3A25471cab-7d6b-4617-9a84-c82cc4040427) e o [controle residual de inversores sob observação parcial](https://arxiv.org/abs/2506.19353) já possuem precedentes. Comparar as hipóteses físicas e os sensores antes de reivindicar novidade.

## 2. Formulação e fronteira experimental

**Caso principal.** [5bus_v3](../../data/switzerland/5bus_v3/SOURCES.md), BESS b1 na barra de baixa tensão de T4, 100 kWh, 40 kW de carga e descarga, 50 kVA, passos de 15 minutos. Avaliar o custo agregado uma vez no medidor do transformador. Usar a barra e seus alimentadores para medir tensão e desequilíbrio. Tratar os resultados do 5bus_v2 como pilotos.

**Base econômica.** O MPC escolhe a potência ativa líquida com horizonte móvel, previsão causal de demanda, tarifa e custos de degradação. A energia terminal tem o mesmo critério de avaliação nos métodos comparados.

**Correção radial por fase.** O MPC replaneja a partir do SoC real. O [coletor residual](../../controllers/residual_sac/collector.py) transforma cinco coordenadas normalizadas em P e Q por fase. A ação nula reproduz o MPC equilibrado.

**Viabilidade por construção.** As duas primeiras coordenadas definem uma direção no plano de soma zero. O maior valor absoluto entre elas determina a fração do caminho entre a base equilibrada e a primeira restrição de fase, carga, descarga ou energia. As três coordenadas restantes distribuem Q conforme a capacidade aparente que sobra em cada fase e o orçamento de perdas após as transferências de P. Sem energia para perdas, ainda é possível redistribuir a descarga sem carregar outras fases.

Treino, validação e [compare_grid](../../tools/compare_grid.py) usam o mesmo cálculo analítico. Os críticos e o replay recebem as cinco coordenadas, com entropia-alvo de −5 nesse espaço. Os pesos antigos de seis ações exigem novo treino. [Dykstra](../../tests/dykstra.py) e SLSQP ficam restritos aos [testes](../../tests/test_residual_projection.py).

O objetivo residual considera excesso de VUF acima de 2%, desgaste e energia perdida em relação à base valorizada ao preço médio de compra do treino. A variante CMDP usa multiplicador adaptativo para o excesso de tensão fora de 0,95–1,05 pu. O orçamento é médio por passo ativo, somando os excessos dos pontos de fase do nó e multiplicando pela duração. Ele não assegura que cada tensão permaneça na banda em todos os instantes.

**Informação disponível.** O ator usa SoC, tensões e ângulos relativos na barra, P/Q anteriores, P/Q e carregamento por fase do medidor, tarifa, calendário e previsões conhecidas antes da ação. O simulador pode usar as tensões internas para recompensa e avaliação. Identificar referências que recebem telemetria interna ou previsão perfeita em grupos separados.

### Estado conferido em 16/12/2026

| Componente | Evidência no código | Pendência para o artigo |
|---|---|---|
| MPC, regras e SAC | [MPC econômico](../../controllers/mpc/node_cost.py), [regras](../../controllers/rules.py), [SAC econômico](../../controllers/sac/node_cost.py) | Congelar configurações e conferir igualdade de informação |
| Residual e CMDP | [Variantes livre, fixa e CMDP](../../controllers/residual_sac/__init__.py), [busca residual](../../controllers/residual_sac/residual.py), [seleção por viabilidade](../../controllers/residual_sac/cmdp.py) | Executar ablações com o mesmo orçamento de experimentação |
| Orçamento | [Configuração](../../controllers/residual_sac/config.json) registra 9,835171 pu·h em 26.976 passos do MPC econômico nos blocos de treino, cerca de 0,000364590 pu·h/passo | Manter o valor congelado na validação e no teste. Recalcular em caso de mudança de cenário, malha, escopo ou modelo físico |
| Avaliação | [compare_grid](../../tools/compare_grid.py) avalia em malha fechada no Torch. [evaluate_controller](../../tools/evaluate_controller.py) reproduz os comandos no OpenDSS | Alinhar métricas de T4 e executar a [validação cruzada](j1-validacao.md) |
| Integração | [MPC econômico](../../controllers/mpc/node_cost.py) recebe limites temporários. O [residual](../../controllers/residual_sac/collector.py) verifica a execução prevista. [Testes](../../tests/test_controller_messages.py) cobrem a interface nomeada | Avaliar B4 e implementar confirmação de mensagens para o nó |

## 3. Campanha experimental

A [matriz de objetivos, controladores e sementes](j1-grid.md) detalha B1–B3, separa pilotos de comparações finais e define como verificar a informação disponível ao Edge MPC.

| Ensaio | Desenho | Resultado a publicar |
|---|---|---|
| B1 · Energia | Ociosa, MPC com previsão, SAC econômico e MPC com previsão perfeita. Mesmo SoC inicial e ajuste terminal | Tabela de custo de energia, desgaste, ajuste terminal e economia frente à bateria ociosa |
| B2 · Serviço | MPC, regras Volt-Var/Volt-Watt e balanceamento, MPC com cada regra, residual e CMDP. Incluir Edge MPC na comparação local após auditoria de informação. Grid MPC interno opcional em separado | Gráfico de custo incremental versus excesso de VUF, com orçamento de tensão e sobrecarga identificados |
| B3 · Ablação | Fixar arquitetura, observações e sementes. Comparar sem correção, correção por regra, residual livre, penalidade fixa e multiplicador adaptativo | Distribuição por semente, curva do multiplicador, frequência de violação e perdas. Verificar se o ganho depende de saturação |
| B4 · Integração mínima | Repetir a mesma trajetória sem mensagem, com faixa nominal e com limites ativos de carga ou descarga. Variar horário, duração e SoC inicial, incluindo saturação por fase | Equivalência sem restrição efetiva, número e duração de violações, pior desvio em kW, energia fora da faixa em kWh e efeito sobre custo, VUF e tensão |
| B5 · Robustez | Com pesos congelados, trocar recarga imediata por recarga tarifária e limitada. Em cenários derivados, incluir PV com curvas locais. Variar um fator por vez e depois combinar | Variação frente ao cenário original e falhas por condição. Registrar se o previsor causal se adapta durante o ensaio |
| B6 · Transferência e física | [Validar o ambiente Torch com o OpenDSS](j1-validacao.md) sob comandos idênticos. Para a transferência entre alimentadores, considerar o IEEE 123 com extensão de baixa tensão documentada. Separar pesos congelados e novo treino | Erros físicos e temporais em FP64, efeito nas conclusões do J1 e resultados por alimentador |

Para B5, usar controladores externos simples e identificados. O ensaio pode começar antes das outras publicações. Para B6, comparar agregados de escopos diferentes também por ponto de fase e unidade de tempo. O segundo alimentador é uma meta de validação, ainda sem resultado confirmado.

**Decisão para J1.** Treinar e avaliar os controladores em malha fechada no Torch. Usar o OpenDSS para validar o ambiente por reprodução dos comandos em malha aberta. O MPC econômico também permite uma verificação em malha fechada. Executar o SAC em malha fechada no OpenDSS é opcional e fica reservado ao estudo de transferência entre simuladores ou à investigação de divergências relevantes.

### Seleção e avaliação

- Treinar nos blocos de 2023 e selecionar nas 12 semanas reservadas. Para o CMDP, a proposta é preferir checkpoints que respeitem o orçamento e minimizar o custo do especialista entre os viáveis. Se nenhum for viável, reportar a menor violação sem declarar atendimento. Conferir o critério usado pelo Optuna antes do estudo.
- Reservar o teste anual contínuo de 2024 para a configuração congelada. Declarar o uso de 2024 nos pilotos anteriores. Para generalização a dados inteiramente inéditos, reservar outro conjunto independente.
- Usar pelo menos cinco sementes pareadas para os agentes aprendidos. Publicar resultados individuais, média, dispersão e diferenças pareadas. Não tratar os passos temporais como réplicas independentes.
- Reportar excesso de VUF em %.h, excesso de tensão em pu.h, tempo e pior valor fora dos limites, carregamento, custo em CHF, desvio líquido em kWh, perdas e diferença de potência aparente entre fases. Tratar a diferença de fases como diagnóstico da hipótese de serviço. Documentar as capacidades exigidas do conversor.
- Em B4, congelar pesos e previsões de entrada para cada par de cenários. Comparar com a mesma política autônoma desde o mesmo estado inicial. Medir a janela limitada e a recuperação posterior. Preservar SoC e histórico, com uma única liquidação terminal. Publicar B4 separadamente dos resultados autônomos.

### B4 · Piloto com restrições aleatórias

**Pergunta.** Treinar com limites temporários melhora a operação sob coordenação sem prejudicar o desempenho autônomo? A geração aleatória ainda está planejada. As probabilidades abaixo são hipóteses para o piloto. O [MPC](../../controllers/mpc/node_cost.py) já aceita janelas explícitas via `set_limits()`.

| Política | Treinamento | Seleção principal | Avaliação com pesos congelados |
|---|---|---|---|
| A | Todos os episódios autônomos | Sem mensagens externas | Operação autônoma, faixa nominal e agendas restritivas fixas |
| B | Sortear episódios com e sem restrições | Mesmo critério autônomo de A | Mesmos cenários, estados iniciais e agendas de A |

Parear sementes e manter arquitetura, observações, orçamento de tensão e número de episódios iguais. O SAC residual continua recebendo a potência base do MPC. A verificação física da ação final vale para ambas as políticas.

#### Sorteio da agenda de B

| Parâmetro | Distribuição inicial |
|---|---|
| Episódio | 50% autônomo e 50% com eventos. Em 80 episódios, esperar cerca de 40 de cada tipo |
| Frequência nos episódios com eventos | Sortear 1, 2 ou 3 eventos por dia com igual probabilidade |
| Início | Sortear entre os passos livres de 15 minutos, sem sobreposição e com duração completa dentro do dia e do episódio |
| Duração | 15 min (10%), 30 min (15%), 1 h (30%), 2 h (30%) ou 4 h (15%) |
| Antecedência do aviso | Imediata (50%), 1 h (25%) ou 4 h (25%) |

A duração média proposta é de 6,4 passos, ou 1,6 h. Para dias de 24 h, a fração esperada de passos sob restrição é aproximadamente `0,5 × 2 × 1,6 / 24 = 6,7%`. Medir a fração realizada. O MPC também pode antecipar decisões entre o aviso e o início da janela.

| Tipo de evento | Probabilidade | Faixa de P total no terminal CA para o BESS de ±40 kW |
|---|---:|---|
| Limitar carga | 35% | [−40, +L] kW |
| Limitar descarga | 35% | [−L, +40] kW |
| Limitar ambas | 20% | [−L, +L] kW |
| Bloquear intercâmbio ativo líquido | 10% | [0, 0] kW |

Nos três primeiros casos, sortear a intensidade e depois uma fração uniforme dentro da faixa. Multiplicar a fração pelo limite nominal de cada sentido. Usar a mesma fração nos dois sentidos quando ambos forem limitados.

| Intensidade | Probabilidade condicional | Potência permitida | L para 40 kW |
|---|---:|---:|---:|
| Leve | 20% | 60–90% | 24–36 kW |
| Moderada | 50% | 25–60% | 10–24 kW |
| Severa | 30% | 0–25% | 0–10 kW |

Com P total nulo, ainda é possível redistribuir potência entre fases e atuar em Q dentro dos limites físicos. Registrar perdas e variação do SoC mesmo nesses intervalos.

#### Implementação proposta

1. Em [config.json](../../controllers/residual_sac/config.json), agrupar os parâmetros em `random_limits`, com `enabled` desativado por padrão. Usar um gerador aleatório separado, derivado da semente do treino e do número da repetição do episódio. Salvar a agenda para reprodução.
2. No [coletor residual](../../controllers/residual_sac/collector.py), sortear a agenda ao reiniciar cada ambiente de treino. Isolar as janelas por ambiente e separar treino e validação, que hoje compartilham o MPC. Guardar a base por ambiente para evitar colisões no mesmo instante. Atualizar também sua leitura no [cálculo de perdas](../../controllers/residual_sac/residual.py) e na [avaliação](../../tools/compare_grid.py).
3. Antes do replanejamento, enviar ao MPC somente os eventos já anunciados, cada um com ID próprio. Se o aviso anteceder o episódio, entregá-lo no primeiro passo. Registrar aviso, início e fim em UTC. Preservar SoC e histórico ao ativar e expirar a faixa.
4. Verificar que duas simulações no mesmo instante podem ter limites diferentes, que um evento ainda desconhecido não altera a ação e que desativar o sorteio reproduz o caminho autônomo. Manter as agendas de avaliação independentes das usadas no treino.

#### Como calibrar o piloto

- **Exposição.** Dividir os passos com faixa ativa pelo total de passos avaliados.
- **Efeito no despacho.** Recalcular a primeira ação do MPC sem limites externos, com o mesmo SoC, instante e previsões. Medir a fração de passos em que a diferença supera a tolerância numérica, separando antecipação e janela ativa. Um teto de 20 kW pode não alterar uma carga planejada de 5 kW.
- **Saturação.** Medir a diferença entre o comando radial e a execução física por fase, além do desvio de P total em relação à base do MPC.
- **Entrega.** Medir violações na soma de P executado e comparar custo, VUF, tensão e desgaste com A, inclusive após a expiração.

Ajustar a distribuição com dados de treino antes da campanha definitiva. Se poucas janelas alterarem o despacho, revisar horários, intensidade e frequência. Manter A como referência para quantificar qualquer perda de desempenho autônomo.

## 4. Como preparar o BESS para reutilização

Implementar os itens abaixo como extensão opcional. Manter o caminho atual quando `limits=None`. O MPC isolado serve de referência e de contingência caso a correção seja inviável.

| Entrega | Comportamento | Teste de aceite |
|---|---|---|
| Cadastro | Informar terminal, ordem das fases, bases, limites e perfis calibrados. P positivo para carga, Q positivo para injeção | Conferir sinais e unidades nos dois simuladores com carga, descarga e Q isolado |
| Estado antes da ação | Expor SoC, energia disponível nas células, limites instantâneos de P para Q nulo e potência base. Identificar medições e estimativas | Variar SoC e verificar os extremos de carga e descarga. A faixa instantânea não garante uma trajetória futura |
| C · Entrada opcional | Validar conexão, unidade, intervalo e faixa. Reaplicar o mesmo identificador sem duplicar efeitos. Intersectar limites simultâneos válidos | Simular mensagem vencida, repetida, fora de ordem e faixa inválida. Registrar motivo e preservar restrições válidas |
| Execução | Replanejar a partir do SoC executado e verificar a soma de P após limites físicos por fase | Ativar e expirar a faixa sem reiniciar o episódio. Com residual nulo, reproduzir o MPC sujeito à mesma faixa |
| Relatório | Registrar instante UTC, ID e faixa ativa, SoC antes e depois, base, proposta, comando admissível e execução P/Q por fase, perdas, saturação e motivo de desvio | Reconstituir o balanço de energia e localizar a etapa que causou cada violação |
| Contingência | Manter limites válidos durante perda de comunicação. Na expiração, retirar só a faixa vencida | Interromper mensagens antes e durante a restrição. Conferir continuidade do MPC e da correção local |
| Pacote congelado | Distribuir pesos, normalização, configurações de MPC e degradação, versão dos ambientes, esquema, exemplos de mensagens e sequência curta reproduzível | Recarregar fora do treinador e reproduzir as ações a partir do mesmo histórico e estado inicial |

### O que o BESS recebe e envia

Usar dicionários no adaptador. Cada mensagem identifica versão, emissor, receptor, conexão, ID e instante UTC conforme o [contrato](../hierarchical-control.md). Cadastrar a ordem das fases em `phases`. Para cada passo de 900 s, associar as mensagens ao mesmo `start`. O relatório é emitido após o passo.

| Momento e direção | Mensagem | Campos específicos e significado |
|---|---|---|
| Antes da decisão, BESS → nó | `status` | `soc_frac`, `available_cell_kwh` acima do SoC mínimo, `feasible_p_min_kw` e `feasible_p_max_kw` para o próximo passo com Q nulo, `limits_ids` já considerados. Informar indisponibilidade em `reason` |
| Antes do despacho, nó → BESS | `limits` opcional | `start`, `step_s`, `steps`, `p_min_kw`, `p_max_kw`. Faixa externa de P total no terminal CA. P positivo carrega. Sem nova mensagem, manter somente as faixas ainda vigentes |
| Ao processar a mensagem, BESS → nó | `limits_ack` | `limits_id`, `status` (`applied`, `scheduled`, `invalid`, `infeasible` ou `expired`) e `reason`. Confirmar processamento não garante entrega de potência |
| Após execução, BESS → nó | `report` | `limits_ids`, `base_p_kw` total do MPC após considerar C, `executed_p_kw` e `executed_q_inj_kvar` por fase, `soc_end_frac`, `saturated`, `violation_kw` e `reason` |

O nó pode usar o último `status` disponível antes de enviar C. O BESS segue sem esperar resposta. Recalcular a viabilidade ao receber limites. Medir a violação pela distância da soma de P executado à faixa vigente, zero dentro dela. Manter a proposta do ator, o comando final e as perdas no registro local de diagnóstico.

Hoje, chamar `status(local)` com a observação de `observe_controller` antes da ação. Após `step`, chamar `report(info, base_p_kw=...)` com o retorno completo do ambiente nomeado. O método compara `requested_action` com `executed_action`. A base do MPC é opcional e fica nula quando omitida. Sem limites externos, `limits_ids` fica vazio e `violation_kw` vale zero. O caminho vetorizado de [compare_grid](../../tools/compare_grid.py) usa `executed_bess` separadamente.

**Teste mínimo de comunicação.** Reproduzir três passos com o mesmo BESS. No primeiro, emitir estado e relatório sem receber mensagem. No segundo, aplicar uma faixa de um passo e correlacionar confirmação e relatório pelo ID. No terceiro, retirar a faixa expirada e verificar que o SoC inicial coincide com o SoC final anterior. Repetir com saturação e conferir o relatório contra o resultado físico. Implementado em `test_three_steps` de [test_controller_messages](../../tests/test_controller_messages.py).

### Como aplicar os limites

1. Chamar `policy.set_limits(mensagem)` no MPC econômico ou na política residual de [compare_grid](../../tools/compare_grid.py). No treinamento residual, usar `trainer.mpc.set_limits(mensagem)` após `prepare()` e antes de calcular as observações. A agenda é comum às simulações paralelas. O SAC isolado continua sem suporte a limites externos. O retorno é o `limits_ack` (`applied`, `scheduled`, `expired` ou `invalid` com `reason`). O argumento opcional `now` indica o instante de recebimento. Sem ele, vale o início da janela.
2. Usar `p_min_kw ≤ 0 ≤ p_max_kw` no terminal CA do BESS. Cada passo com início em `[start, start + steps × step_s)` recebe a restrição. Informar fuso horário e alinhar o início à malha de simulação. O padrão é 900 s. IDs diferentes acumulam restrições por interseção. Reutilizar o mesmo ID substitui sua janela, inclusive o ID implícito `default`. Para limpar a agenda, usar `set_limits(None)`.
3. O MPC restringe carga e descarga em todo o horizonte conhecido. A saída radial preserva a base de potência total com ou sem faixa. O [teste de despacho](../../tests/test_dispatch_metrics.py) cobre a redistribuição por fase com potência líquida nula.

### Exemplo de C para B4

```json
{
  "version": "0.1",
  "id": "b4-001",
  "sender": "scripted_T4",
  "receiver": "b1",
  "connection_id": "b1_ac",
  "issued_at": "2023-06-15T10:00:00Z",
  "start": "2023-06-15T10:00:00Z",
  "step_s": 900,
  "steps": 8,
  "type": "limits",
  "p_min_kw": -40,
  "p_max_kw": 10
}
```

Das 10h às 12h UTC, uma carga planejada de +30 kW precisa ser revista. O BESS pode carregar até +10 kW, ficar ocioso ou descarregar se o estado permitir. O limite se aplica ao BESS. A importação de T4 também depende das demais cargas, geração e perdas.

**Para J3.** Reutilizar o estado e o histórico para simular alternativas, estimar custo de oportunidade e recuperação, negociar e registrar compromissos. Seguimento firme de P/Q, reserva e garantia de VUF exigem validação própria. Nenhum desses serviços integra os critérios de conclusão de J1.

## 5. Sequência de entrega

O [plano do operador do BESS](../bess-operator.md) organiza a implementação futura de ofertas, compromissos e liquidação sem condicionar a conclusão de J1 à negociação.

1. **Fechar a base física e econômica.** Executar os testes de energia, previsão, orçamento e métricas de despacho. Fixar versões e concluir B1.
2. **Isolar o ganho do aprendizado.** Executar B2 e B3 com sementes pareadas. Comparar base do MPC, comando radial e execução. Identificar resultados anteriores à parametrização radial.
3. **Testar C isoladamente.** Injetar faixas por roteiro em B4 e publicar uma sequência reproduzível com ativação, falhas e recuperação.
4. **Delimitar a generalização.** Concluir B5 e B6, documentar divergências entre ambientes e congelar a versão de transferência.
5. **Entregar o agente.** Fornecer a versão congelada, o esquema de limites e exemplos de relatórios para integração posterior, reproduzíveis sem treinador ou coordenador.

O artigo pode ser avaliado de forma independente com B1–B6. Os critérios de integração não exigem treinar neste repositório o agregador de veículos, o controlador PV, os coordenadores ou uma LLM.
