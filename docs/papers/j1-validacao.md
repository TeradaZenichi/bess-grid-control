# J1 · Validação do ambiente Torch com o OpenDSS

[Plano do J1](j1-bess.md) · [Controladores e comandos de execução](../controllers.md) · [Validação isolada do solver](../../torch_environment/docs/solver-validation.md)

**Decisão de 17/12/2026.** A evidência principal sobre desempenho do controlador vem da operação em malha fechada no Torch. O OpenDSS permite verificar se os resultados elétricos e econômicos que sustentam o artigo se mantêm quando outro simulador recebe a mesma sequência de comandos.

| Ensaio | Como o controlador decide | O que demonstra |
|---|---|---|
| Torch em malha fechada | A cada 15 minutos, o controlador usa as observações disponíveis no Torch, incluindo as consequências das ações anteriores | Desempenho autônomo, custo, redução do VUF e atendimento ao orçamento médio de tensão |
| OpenDSS em malha aberta para o BESS | Reproduzir P e Q por fase solicitados no Torch. O OpenDSS atualiza a rede e o SoC a cada passo, sem realimentar o ator | Concordância física e temporal sob os mesmos comandos |
| MPC econômico em malha fechada no OpenDSS | Replanejar a partir do SoC do OpenDSS com as estimativas e previsões compartilhadas com o Torch | Verificação complementar do despacho econômico |
| SAC em malha fechada no OpenDSS, opcional | Reconstruir as observações e o histórico com as medições do OpenDSS e recalcular as ações com pesos congelados | Transferência da política entre simuladores |

O replay não permite concluir que o SAC escolheria as mesmas ações se recebesse medições do OpenDSS. Mesmo um erro pequeno de tensão pode mudar a decisão seguinte. O Torch também usa primitivas do OpenDSS para compilar a rede. A comparação verifica a solução numérica e a evolução dos dispositivos, com independência limitada quanto à topologia.

## Protocolo B6

### V1 · Fluxo de potência

Fixar topologia, bases, fases e injeções efetivas nas barras. Cobrir bateria ociosa, carga e descarga máximas, injeção e absorção de Q, transferências entre fases, alta geração fotovoltaica e demanda elevada. Comparar convergência, magnitudes e ângulos de tensão, VUF, correntes, potência no transformador e perdas. Registrar casos sem convergência e conferir a validade do modelo de potência constante.

### V2 · Evolução temporal

Usar o mesmo caso, SoC inicial, tarifas, carga, geração e sessões de veículos. Alinhar instantes em UTC, ordem das fases e sinais no terminal CA do BESS. P positivo indica carga e Q positivo indica injeção. Executar 2024 continuamente em passos de 15 minutos, sem sincronizar novamente o SoC entre simuladores.

Reproduzir o **comando solicitado**, antes da limitação física. Comparar P/Q executados por fase, saturação, trajetória e valor final do SoC, perdas do inversor, energia importada e exportada e custo. Se houver divergência, localizar o primeiro passo e distinguir diferenças de comando, execução dos dispositivos e fluxo de potência. Para isolar o solver, repetir V1 com as mesmas injeções efetivas.

### V3 · Robustez das conclusões

Reproduzir os despachos da bateria ociosa, MPC econômico, MPC com balanceamento, residual livre, penalidade fixa e CMDP. Registrar a configuração, a semente e o checkpoint de cada trajetória. Comparar o ganho de cada método sobre a mesma referência nos dois simuladores. Informar se muda a ordenação dos métodos ou a classificação de atendimento ao orçamento de tensão.

Se a divergência for comparável ao ganho atribuído ao SAC ou mudar uma conclusão, investigar as causas antes de publicar o ganho. Se persistir uma dúvida sobre o efeito da realimentação, executar o SAC congelado em malha fechada no OpenDSS em janelas críticas. Essa etapa também será necessária caso o artigo reivindique transferência da política para o OpenDSS.

## Métricas que precisam ser alinhadas

O [compare_grid](../../tools/compare_grid.py) (termos do Torch) e o [evaluate_controller](../../tools/evaluate_controller.py) (penalidades numpy sobre as medições brutas do OpenDSS) usam as mesmas definições de [controllers/objectives.py](../../controllers/objectives.py): conta no medidor de T4, excessos de tensão e VUF nas barras do nó e sobrecarga de T4 somada nas fases, por passo e por ano. Em 26/01/2023, com os mesmos comandos (ociosa, MPC, balanceamento), os dois simuladores diferiram em cerca de 2e-8 no custo e até 6e-5 nos excessos, em termos relativos. Falta a comparação do ano completo.

- **Tensão.** Em T4, incluir a barra de baixa tensão e os alimentadores associados. Somar, por ponto de fase e passo, a distância fora de 0,95–1,05 pu multiplicada por 0,25 h. Reportar pu·h e a média por passo usada pelo CMDP.
- **VUF.** Nas mesmas barras trifásicas, calcular a razão entre os módulos das sequências negativa e positiva em %. Somar o excesso acima de 2% por barra e passo multiplicado por 0,25 h. Reportar %·h, tempo em violação e pior valor.
- **Economia.** Comparar primeiro a fatura de energia no medidor de T4, contabilizada uma vez. Para comparar o custo total do Torch, acrescentar o mesmo desgaste e o mesmo ajuste terminal ao resultado do OpenDSS. Liquidar o SoC apenas no fim do horizonte.

### Metas iniciais do piloto

Valores propostos para orientar a investigação. Ainda precisam ser calibrados na validação antes do teste anual. Não são limites normativos nem resultados medidos.

| Indicador | Meta inicial |
|---|---:|
| Erro absoluto médio e máximo de magnitude de tensão | < 0,0001 pu e < 0,001 pu |
| Erro absoluto médio de VUF | < 0,01 ponto percentual |
| Erro absoluto máximo do SoC | < 0,01 ponto percentual |
| Diferença relativa no custo anual | < 0,1% |
| Diferença relativa nas perdas anuais | < 1% |
| Diferença relativa em cada excesso acumulado de VUF e de tensão | < 1% |

Calcular diferenças relativas com o módulo do resultado do OpenDSS como denominador. Para referências próximas de zero, usar diferenças absolutas nas unidades originais. Reportar também a margem até o orçamento de tensão, pois uma diferença pequena pode mudar o atendimento ao limite.

## Execução atual

1. Em [tools/compare_grid.py](../../tools/compare_grid.py), selecionar `WINDOWS = "test"` e executar `python -m tools.compare_grid` com os nomes dos controladores desejados. Para o residual, passar `residual_sac/<run>` sem a semente. A ferramenta inclui todas as sementes disponíveis.
2. Em [controllers/config.json](../../controllers/config.json), definir `evaluation.replay` com um nome de controlador, por exemplo `mpc` ou `residual_sac/<run>/seed_42`, e manter `step_limit` nulo para o ano completo. Executar `python -m tools.evaluate_controller`. A ferramenta gera novamente a trajetória no Torch e envia os comandos ao OpenDSS. Usar o mesmo checkpoint e configuração do primeiro passo.
3. Para a verificação complementar do MPC em malha fechada, usar `evaluation.replay = null` e comparar o mesmo ano. Registrar em cada tabela o simulador, a modalidade e a fronteira de medição.
