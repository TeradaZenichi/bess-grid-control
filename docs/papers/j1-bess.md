# J1 · Controlador local de uma bateria trifásica

Artigo de revista deste repositório · [Índice de publicações](README.md) · [Controladores](../controllers.md) · [Comparações de rede](../grid-baselines.md)

**Título provisório** — *A Locally Observable Multi-Service Battery Energy Storage Controller for Unbalanced Distribution Networks Using Residual Reinforcement Learning*

**Pergunta.** Com medições da bateria e do transformador, quanto desequilíbrio de tensão nas barras internas é possível reduzir sem exceder um orçamento de tensão e quanto custa oferecer esse serviço em relação ao MPC econômico?

A demonstração termina em uma bateria que recebe diretivas de um emissor programado. Não exige um coordenador aprendido, acesso às medições internas em operação ou controle dos outros equipamentos.

## 1. Hipóteses e contribuições a demonstrar

| Hipótese | Evidência necessária | Resultado que limita a conclusão |
|---|---|---|
| H1. A correção trifásica aprendida acrescenta valor ao MPC econômico | Reduzir excesso de VUF frente ao MPC com regra de balanceamento sob o mesmo conjunto de sensores. Reportar custo incremental, perdas e saturação | Se o ganho exigir informações do interior ou grande alteração da potência líquida, quantificar essa dependência |
| H2. O multiplicador adaptativo melhora o compromisso entre tensão e desequilíbrio | Comparar residual livre, penalidade fixa calibrada e CMDP sob o mesmo orçamento de experimentação | Se a penalidade fixa empatar, atribuir o ganho à correção residual e delimitar o benefício do CMDP |
| H3. A bateria consegue trocar de serviço sem reiniciar sua operação | Medir resposta ao pedido, continuidade do SoC, custo de recuperação e efeito sobre o serviço seguinte | Se só funcionar com reinicialização ou horários conhecidos, restringir a alegação de autonomia |
| H4. A política tolera mudanças nos recursos vizinhos | Congelar os pesos e variar recarga, geração e localização elétrica, separando transferência de novo treinamento | Publicar os cenários em que o agente perde desempenho e quais ajustes foram necessários |

A contribuição candidata combina separação entre gestão temporal e atuação por fase, observação limitada, restrição média explícita e avaliação de trocas. A [redistribuição de potência em BESS](https://repository.tudelft.nl/record/uuid%3A25471cab-7d6b-4617-9a84-c82cc4040427) e o [controle residual de inversores sob observação parcial](https://arxiv.org/abs/2506.19353) já possuem precedentes. Comparar as hipóteses físicas e os sensores antes de reivindicar novidade.

## 2. Formulação e fronteira experimental

**Caso principal.** [5bus_v3](../../data/switzerland/5bus_v3/SOURCES.md), BESS b1 na barra de baixa tensão de T4, 100 kWh, 40 kW de carga e descarga, 50 kVA, passos de 15 minutos. Avaliar o custo agregado uma vez no medidor do transformador. Usar a barra e seus alimentadores para medir tensão e desequilíbrio. Tratar os resultados do 5bus_v2 como pilotos.

**Modo econômico.** O MPC escolhe a potência ativa líquida com horizonte móvel, previsão causal de demanda, tarifa e custos de degradação. A energia terminal tem o mesmo critério de avaliação nos métodos comparados.

**Modo de balanceamento.** O MPC replaneja a partir do SoC real. O ator recebe também a potência base, redistribui P com soma das correções igual a zero e propõe Q por fase. Para cada fase, o comando ativo é P do MPC dividido por três mais a correção. A soma zero vale no comando. Conferir separadamente a execução após os limites do inversor e da bateria.

O objetivo residual considera excesso de VUF acima de 2%, desgaste e energia perdida em relação à base valorizada ao preço médio de compra do treino. A variante CMDP usa multiplicador adaptativo para o excesso de tensão fora de 0,95–1,05 pu. O orçamento é médio por passo ativo, somando os excessos dos pontos de fase do nó e multiplicando pela duração. Ele não assegura que cada tensão permaneça na banda em todos os instantes.

**Informação disponível.** O ator usa SoC, tensões e ângulos relativos na barra, P/Q anteriores, P/Q e carregamento por fase do medidor, tarifa, calendário e previsões conhecidas antes da ação. O simulador pode usar as tensões internas para recompensa e avaliação. Identificar referências que recebem telemetria interna ou previsão perfeita em grupos separados.

### Estado conferido em 15/12/2026

| Componente | Evidência no código | Pendência para o artigo |
|---|---|---|
| MPC, regras e SAC | [MPC econômico](../../controllers/mpc/node_cost.py), [regras](../../controllers/rules.py), [SAC econômico](../../controllers/sac/node_cost.py) | Congelar configurações e conferir igualdade de informação |
| Residual e CMDP | [Seleção de variantes](../../controllers/residual_sac/__init__.py), [recompensa](../../controllers/residual_sac/residual.py), [multiplicador](../../controllers/residual_sac/cmdp.py) | Incluir a ablação com peso fixo. Confirmar seleção de checkpoint e busca de hiperparâmetros coerentes com a métrica escolhida |
| Orçamento | [Configuração](../../controllers/residual_sac/config.json) registra 3,095706 pu.h em 8.064 passos do MPC econômico de validação, cerca de 0,000383892 pu.h/passo | Fixar o valor antes do teste. Recalcular em caso de mudança de cenário, malha, escopo ou modelo físico |
| Avaliação | [compare_grid](../../tools/compare_grid.py) já mede desvio, saturação, transferência e perdas. A leitura de checkpoints usa seed_42 | Avaliar todas as sementes. Validar o caminho residual completo em OpenDSS, inclusive troca de modo |
| Integração | [BaseController](../../controllers/base.py) recebe observação e objetivo. O [coletor residual](../../controllers/residual_sac/collector.py) calcula a base do MPC | Implementar o adaptador de diretivas, as ofertas e os relatórios. Os ensaios curtos de funcionamento não comprovam desempenho |

## 3. Campanha experimental

| Ensaio | Desenho | Resultado a publicar |
|---|---|---|
| B1 · Energia | Ociosa, MPC com previsão, SAC econômico e MPC com previsão perfeita. Mesmo SoC inicial e ajuste terminal | Tabela de custo de energia, desgaste, ajuste terminal e economia frente à bateria ociosa |
| B2 · Serviço | MPC, regras Volt-Var/Volt-Watt e balanceamento, MPC com cada regra, Edge MPC, residual, CMDP. Mostrar Grid MPC com informação interna em separado | Gráfico de custo incremental versus excesso de VUF, com orçamento de tensão e sobrecarga identificados |
| B3 · Ablação | Fixar arquitetura, observações e sementes. Comparar sem correção, correção por regra, residual livre, penalidade fixa e multiplicador adaptativo | Distribuição por semente, curva do multiplicador, frequência de violação e perdas. Verificar se o ganho depende de saturação |
| B4 · Trocas | Iniciar com quatro horas econômicas, duas de balanceamento e retorno ao econômico. Variar SoC, horário e duração. Parear agenda programada e aleatória com o mesmo tempo de serviço. Incluir os dois modos permanentes | Séries de comando, execução, SoC, tensão, VUF e custo antes, durante e depois do pedido. Medir tempo de resposta e recuperação |
| B5 · Robustez | Com pesos congelados, trocar recarga imediata por recarga tarifária e limitada. Em cenários derivados, incluir PV com curvas locais. Variar um fator por vez e depois combinar | Variação frente ao cenário original e falhas por condição. Registrar se o previsor causal se adapta durante o ensaio |
| B6 · Transferência e física | Repetir os principais métodos em um segundo alimentador, candidato IEEE 123 com extensão de baixa tensão documentada. Verificar convergência e custo em FP64. Separar transferência sem treino e novo treino | Tabela por rede e comparação Torch/OpenDSS com comandos idênticos, seguida de operação em malha fechada |

Para B5, usar controladores externos simples e identificados. O ensaio pode começar antes das outras publicações. Para B6, comparar agregados de escopos diferentes também por ponto de fase e unidade de tempo. O segundo alimentador é uma meta de validação, ainda sem resultado confirmado.

### Seleção e avaliação

- Treinar nos blocos de 2023 e selecionar nas 12 semanas reservadas. Para o CMDP, a proposta é preferir checkpoints que respeitem o orçamento e minimizar o custo do especialista entre os viáveis. Se nenhum for viável, reportar a menor violação sem declarar atendimento. Conferir o critério usado pelo Optuna antes do estudo.
- Reservar o teste anual contínuo de 2024 para a configuração congelada. Declarar o uso de 2024 nos pilotos anteriores. Para generalização a dados inteiramente inéditos, reservar outro conjunto independente.
- Usar pelo menos cinco sementes pareadas para os agentes aprendidos. Publicar resultados individuais, média, dispersão e diferenças pareadas. Não tratar os passos temporais como réplicas independentes.
- Reportar excesso de VUF em %.h, excesso de tensão em pu.h, tempo e pior valor fora dos limites, carregamento, custo em CHF, desvio líquido em kWh, perdas e diferença de potência aparente entre fases. Tratar a diferença de fases como diagnóstico da hipótese de serviço. Documentar as capacidades exigidas do conversor.
- Para as trocas, medir o efeito durante o pedido e na recuperação contra uma trajetória econômica com o mesmo estado inicial e entradas exógenas. Avaliar o orçamento por janela de serviço e no horizonte integral, deixando claro qual deles foi usado na calibração. Liquidar o SoC somente no fim da janela de avaliação, sem liquidação nas trocas.

## 4. Como preparar o BESS para reutilização

Implementar um adaptador pequeno sobre os controladores atuais seguindo o [contrato](../hierarchical-control.md). Cada item abaixo é uma entrega proposta, com um teste observável.

| Entrega | Comportamento | Teste de aceite |
|---|---|---|
| Cadastro | Informar terminal, ordem das fases, bases, limites e perfis calibrados. P positivo para carga, Q positivo para injeção | Conferir sinais e unidades nos dois simuladores com carga, descarga e Q isolado |
| Oferta | Publicar operação de referência e alternativas com validade, duração, custo incremental, condição de SoC e recuperação. Para balanceamento, distinguir previsão de garantia | Recalcular em SoC baixo, intermediário e alto. Rejeitar combinações de máximos P/Q incompatíveis e ofertas vencidas |
| Pedido e resposta | Aceitar apenas modos cadastrados, com início e duração. Confirmar, recusar com motivo ou oferecer alternativa | Repetir um identificador, pedir perfil inexistente e emitir pedido concorrente. Verificar idempotência e ausência de dupla reserva |
| Execução | Manter um único SoC físico, o histórico de observações e a potência base atualizados. Replanejar a partir do estado executado | Trocar de modo no meio do episódio e conferir continuidade da energia. Com correção nula, reproduzir o MPC |
| Relatório | Registrar pedido, compromisso, potência base, comando P/Q, execução, perdas, saturação e motivo de indisponibilidade, com tempos UTC | Reconstituir o balanço de energia e distinguir desvio físico de comando construído incorretamente |
| Contingência | Manter o compromisso válido enquanto viável. Após expiração, retornar ao modo econômico respeitando limites permanentes | Simular atraso, ausência de mensagem e mudança de disponibilidade. Medir serviço perdido e recuperação |
| Pacote congelado | Distribuir pesos, normalização, configurações de MPC e degradação, versão dos ambientes, esquema, exemplos de mensagens e sequência curta reproduzível | Recarregar fora do treinador e reproduzir as ações a partir do mesmo histórico e estado inicial |

**Exemplo mínimo de solicitação ao adaptador.** O cadastro vincula o perfil ao cenário e ao orçamento usado no treino. O emissor simulado usa UTC e duração de oito passos.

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
  "service": "phase_balance",
  "profile": "case5_v3_cmdp"
}
```

O aceite significa ativar o especialista durante duas horas. Uma garantia quantitativa de VUF exigiria referência, tolerância, medição disponível e validação adicional. Uma política congelada não passa a aceitar orçamentos arbitrários por receber um número diferente na mensagem.

## 5. Sequência de entrega

1. **Fechar a base física e econômica.** Executar os testes de energia, previsão, orçamento e métricas de despacho. Fixar versões e concluir B1.
2. **Isolar o ganho do aprendizado.** Completar peso fixo, avaliação multissemente e seleção. Executar B2 e B3. Analisar a potência realmente executada antes de introduzir projeções adicionais.
3. **Demonstrar que a bateria pode ser coordenada.** Implementar o adaptador e o emissor, executar B4 e publicar uma sequência reproduzível com falhas e recuperação.
4. **Delimitar a generalização.** Concluir B5 e B6, documentar divergências entre ambientes e congelar a versão de transferência.
5. **Entregar o agente.** Fornecer a versão congelada para testes com outros recursos. A interface inicial oferece escolha de modo. Se a integração futura exigir limites firmes de importação, reserva ou seguimento P/Q, acrescentar e validar esses serviços antes de anunciá-los.

O artigo pode ser avaliado de forma independente com B1–B6. Os critérios de integração não exigem treinar neste repositório o agregador de veículos, o controlador PV, os coordenadores ou uma LLM.
