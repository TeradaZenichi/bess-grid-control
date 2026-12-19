# Integração dos contratos do BESS · especificação matemática

[Plano P0–P6 e referências](bess-operator.md) · [Contrato v0.3](hierarchical-control.md) · [Notação](notation.md) · [Cenários de cooperação](stakeholders.md)

**Primeira entrega.** Contratar uma trajetória de potência ativa total no terminal CA da bateria. O MPC decide a potência líquida e o SAC residual escolhe a distribuição entre fases e a potência reativa. J1 continua autônomo. Para J3, um comprador simulado exercita D antes de integrar o coordenador nodal. Em J4, a rede contrata o nó. O BESS permanece com a mesma interface.

## Mapa das mudanças

| Etapa | Situação atual | Alteração proposta |
|---|---|---|
| C | [PowerLimits e NodeCostMPC](../controllers/mpc/node_cost.py) recebem faixas temporárias. [BaseController](../controllers/base.py) expõe diagnóstico | Preservar C e separar o diagnóstico privado da mensagem pública |
| P0 | **Feito (19/12/2026).** `solve()` em [node_cost.py](../controllers/mpc/node_cost.py) devolve P, energia e custo por parcela, ou `None` se inviável. `plan()` mantém a saída | — |
| P1–P2 | **Feito (19/12/2026).** [flexibility.py](../controllers/mpc/flexibility.py): `offer()` cota um perfil absoluto (`p_kw`) ou uma redução (`reduction_kw`), com preço igual ao custo de oportunidade e recuperação. `public()` filtra as mensagens I2 por `FIELDS` | Várias opções por pedido e margem acima do piso |
| P3 | **Feito (19/12/2026).** `respond()` aceita uma vez por `request_id`: recusa oferta vencida, pagamento abaixo do preço, conflito e inviabilidade | Contraproposta e mais de um compromisso por passo |
| P4 | **Feito (19/12/2026).** O compromisso aceito vira janelas firmes do `PowerLimits` (`set_limits(..., firm=True)`), que podem excluir o zero. O LP impõe as janelas como linhas de `A_ub`. Se D for inviável, o [EconomicMPC](../controllers/mpc/grid.py) refaz o plano só com C | Conferir a execução física com o residual em malha fechada |
| P5 | **Feito (19/12/2026).** `deliver(report)` gera o registro público por pedido e passo (P executado e erro em relação à faixa). `settle_service()` compara o valor do comprador com o pagamento acordado vezes a fração de passos entregues: `pending` enquanto faltar passo, `disputed` se diferir e `settled` uma única vez | Pagamento proporcional ao erro em kW e liquidação de pedidos não entregues por recuo para C |
| P6 | **Feito (19/12/2026).** [test_bess_flexibility.py](../tests/test_bess_flexibility.py): comprador por roteiro em malha fechada no Torch com o MPC puro (pedido, oferta, aceite, quatro passos entregues, liquidação única) | Repetir com MPC + residual treinado e ensaios pareados com e sem pedido |

Usar $t\in\mathcal T$ para o instante de decisão, $k\in\mathcal K$ para o deslocamento no horizonte, $\tau=t+k$ para o passo planejado e $j\in\mathcal J$ para a fase. Omitir o índice do dispositivo quando fixo. Potência em kW, reativo em kvar, energia em kWh, tempo em horas e custos em CHF. P positivo carrega. Q positivo injeta. $[x]_+=\max(x,0)$.

## C · Disponibilidade e validade temporal

**Preservar** `set_limits()`, `limits_at()` e `horizon_limits()`. Cada mensagem $m$ vale no intervalo semiaberto definido por `start`, `steps` e `step_s`. Entre janelas simultâneas, aplicar a interseção.

$$
\mathcal W_m=[t_m^{\text{start}},t_m^{\text{start}}+N_m\Delta t_m),\qquad
\mathcal M_t=\{m:t\in\mathcal W_m\}.
$$

$$
\underline P_t^{\text{lim}}=\max_{m\in\mathcal M_t}\underline P_m^{\text{lim}},
\qquad
\overline P_t^{\text{lim}}=\min_{m\in\mathcal M_t}\overline P_m^{\text{lim}}.
$$

Com conjunto vazio usar $-\infty,+\infty$. O contrato C atual exige $\underline P_t^{\text{lim}}\le 0\le\overline P_t^{\text{lim}}$. Logo, limitar a carga a zero ainda permite ociosidade. Uma descarga obrigatória requer D confirmado.

Para `status()`, com $E_t=\text{SoC}_t E^{\text{cap}}$, despacho equilibrado e Q nulo, a faixa instantânea é

$$
\underline P_t^{\text{feas}}=\max\left(\underline P_t^{\text{lim}},-P^{\text{dis,max}},-S^{\text{max}},
-\frac{(E_t-E^{\text{min}})\eta^{\text{dis}}}{\Delta t}\right),
$$

$$
\overline P_t^{\text{feas}}=\min\left(\overline P_t^{\text{lim}},P^{\text{ch,max}},S^{\text{max}},
\frac{E^{\text{max}}-E_t}{\eta^{\text{ch}}\Delta t}\right).
$$

**Teste.** Sobrepor janelas com tetos de 10 e 3 kW. Verificar a sequência 10, 3, 10 e retorno ao limite físico. A faixa de um passo não garante disponibilidade durante uma hora.

## P0 · Tornar o custo do MPC consultável

Em [node_cost.py](../controllers/mpc/node_cost.py), separar a montagem e solução do LP da seleção da trajetória. Retornar internamente sucesso, motivo, $P$, $E$, importação, exportação e custo. Conferir o estado de `linprog` antes de acessar `x`. Distinguir inviabilidade de uma falha numérica.

Usar $c_\tau,d_\tau\ge0$ para carga e descarga do LP, $m_\tau,x_\tau\ge0$ para importação e exportação no medidor de T4 e $L_\tau$ para a carga prevista sem a bateria. O modelo econômico existente é

$$
P_\tau=c_\tau-d_\tau,\qquad m_\tau-x_\tau=L_\tau+P_\tau,
$$

$$
E_{\tau+1}=E_\tau+\Delta t\left(\eta^{\text{ch}}c_\tau-
\frac{d_\tau}{\eta^{\text{dis}}}\right),\qquad
E^{\text{min}}\le E_{\tau+1}\le E^{\text{max}}.
$$

Preservar os limites de carga e descarga e a faixa C. Conferir também $|P_\tau|\le S^{\text{max}}$ para a base equilibrada. No caso de 40 kW e 50 kVA essa última restrição já é satisfeita pela potência nominal.

$$
C^{\text{energy}}=\Delta t\sum_{k\in\mathcal K}
(\pi_\tau^{\text{buy}}m_\tau-\pi_\tau^{\text{sell}}x_\tau),
$$

$$
C^{\text{wear}}=\Delta t\sum_{k\in\mathcal K}\left[
\frac{\kappa^{\text{cycle}}}{2}\left(\eta^{\text{ch}}c_\tau+
\frac{d_\tau}{\eta^{\text{dis}}}\right)
+\kappa^{\text{calendar}}[E_{\tau+1}-E^{\text{calendar}}]_+\right],
$$

$$
B=C^{\text{energy}}+C^{\text{wear}}-\pi^{\text{terminal}}E_{t+H},
\qquad E^{\text{calendar}}=\text{SoC}^{\text{calendar}}E^{\text{cap}}.
$$

Os coeficientes correspondem a `cycle_cost`, `calendar_cost`, `calendar_soc` e `terminal_price`. O último termo é o valor residual do LP. Não somar novamente um ajuste de SoC à cotação. Na avaliação realizada, manter o critério terminal comum de J1.

**Teste.** Comparar a soma das parcelas com `result.fun`. Sem D, preservar o despacho anterior. Se houver múltiplos ótimos, conferir custo e viabilidade e registrar a diferença de trajetória. Verificar carga e descarga simultâneas no LP. Se a trajetória líquida não reproduzir a energia prevista, não ofertá-la.

## P1 · Converter pedidos em trajetórias e cotar

Antes de consultar D, congelar o estado, a previsão disponível, C, as obrigações anteriores e a referência autônoma $P_\tau^{\text{ref}}$. Para redução positiva $R_\tau$, converter uma única vez para alvo absoluto. Se o pedido já for absoluto, usá-lo diretamente.

$$
P_\tau^{\text{req}}=P_\tau^{\text{ref}}-R_\tau,\qquad
\mathcal W_o\subseteq\{t,\ldots,t+H-1\}.
$$

Para cada opção $o$, em cada passo da janela, acrescentar duas linhas a `A_ub` e `b_ub` do LP. Reutilizar a mesma construção para obrigações anteriores já aceitas.

$$
\begin{aligned}
c_\tau-d_\tau &\le P_\tau^{\text{req}}+\varepsilon^{\text{P}},\\
-c_\tau+d_\tau &\le -P_\tau^{\text{req}}+\varepsilon^{\text{P}}.
\end{aligned}
$$

A tolerância é contratual, em kW. Se o serviço exigir seguir o centro, cotar com igualdade e reservar a tolerância à medição. Na primeira versão, usar a faixa tanto na cotação quanto na execução e publicar o perfil planejado dentro dela.

Simular a recuperação até $u$, primeiro instante após a janela em que o estado volta à banda acordada em torno da referência. Seja $f$ o fim exclusivo do serviço e $\delta^{\text{E}}$ a tolerância em kWh.

$$
u=\min\{v\in\mathcal T:f\le v\le t+H,\ |E_{o,v}-E_v^{\text{ref}}|\le\delta^{\text{E}}\},
\qquad T_o^{\text{rec}}=(u-f)\Delta t.
$$

$$
E_o^{\text{rec}}=\Delta t\sum_{\tau=f}^{u-1}[P_{o,\tau}-P_\tau^{\text{ref}}]_+.
$$

Essa energia mede importação adicional relativa no terminal após uma redução. Para aumento de carga, inverter a diferença e identificar o sentido. Se a recuperação tiver prazo firme $v$, impor $|E_{o,v}-E_v^{\text{ref}}|\le\delta^{\text{E}}$ no LP. Se o perfil exigir recuperação e faltar horizonte ou solução, recusar. Sem prazo obrigatório, declarar recuperação desconhecida quando não observada.

**Teste.** Uma opção idêntica à referência tem custo incremental zero dentro da precisão do solver. Testar janela parcial, SoC mínimo, recuperação inviável e repetição da cotação sem mutação do estado real.

## P2 · Preço e visibilidade I2

Resolver a referência e a opção sob as mesmas condições. O custo de oportunidade é assinado. A primeira política de preço adota margem zero.

$$
C_o^{\text{opp}}=B_o-B^{\text{ref}},\qquad
M_o^{\text{min}}=[C_o^{\text{opp}}]_+,\qquad
M_o^{\text{ask}}=M_o^{\text{min}}.
$$

O custo atual representa a conta de T4 mais desgaste e valor terminal. Interpretá-lo como custo privado exige que o titular seja responsável por essa conta. Para outro proprietário, definir a tarifa de liquidação no terminal antes de habilitar a decisão econômica.

| Registro | Conteúdo |
|---|---|
| Privado | Estado inicial, SoC futuro, modelo, custos por parcela, preço mínimo, previsões internas e falhas do solver |
| `offer` I2 | Identificadores, referência, trajetórias indivisíveis, janela, validade da oferta, preço pedido, recuperação e incerteza |
| `request` | Pedido, opção, alvo, tolerância, janela, pagamento e regra de liquidação |
| `response` | Pedido, decisão e eventual nova oferta. Usar motivo público genérico em recusas |
| `report` | Pedido, instantes, potência executada, erro e situação da recuperação |
| `settlement` | Pedido, valor reconhecido e motivo |

Gerar mensagens por lista de campos permitidos. Nunca enviar `status()` ou `report()` completos ao comprador em I2. As opções são mutuamente exclusivas para o mesmo recurso e período. Não combinar extremos de perfis distintos.

**Teste.** Verificar chaves públicas em sucesso, contraproposta e erro. Com custos 16,50 e 20,50 CHF, o preço mínimo é 4 CHF. Com diferença negativa, preservar o benefício privado e ofertar a partir de zero.

## P3 · Aceite e reserva

Ao receber a seleção, verificar `valid_until`, identidade, preço e estado atual. Recalcular a viabilidade mantendo a referência contratual. Seja $\mathcal O_t^{\text{valid}}$ o conjunto de opções vigentes, verificadas fisicamente e compatíveis com compromissos anteriores.

$$
\sigma_{o,t}=
\begin{cases}
\text{accepted} & o\in\mathcal O_t^{\text{valid}}\ \land\ M_o^{\text{offer}}\ge M_o^{\text{min}},\\
\text{counteroffer} & \text{se a seleção falhar e houver alternativa},\\
\text{rejected} & \text{nos demais casos}.
\end{cases}
$$

A regra econômica vale em S3. Em S1 o operador comum decide entre alternativas viáveis. Em S2 não há negociação. Pagamento zero difere de preço ausente, que representa consulta.

Registrar `request_id`, `offer_id`, `option_id`, `connection_id`, referência, alvo, tolerância, valor confirmado, recuperação e regra de pagamento. Reservar somente após aceite. Na primeira versão, admitir apenas um perfil absoluto de P por passo e bateria. Mesmo em janelas disjuntas, resolver os compromissos juntos para detectar conflitos de energia.

**Teste.** Mensagem idêntica repetida devolve a decisão registrada. Recusar mudança de conteúdo com o mesmo identificador. Testar preço de 3,99 e 4 CHF para piso de 4 CHF, expiração, sobreposição e duas descargas individualmente possíveis que juntas excedem a energia disponível.

## P4 · Execução com MPC e SAC residual

Em `NodeCostMPC.act()` encaminhar as obrigações junto às janelas C. Em `EconomicMPC.act()` selecionar por pista e instante as restrições de P1 e aplicar só o primeiro passo. Se duas pistas puderem compartilhar o instante com SoC ou contratos diferentes, separar o registro e a base por pista. Hoje `ResidualCollector.base` usa apenas o índice temporal.

Para obrigações confirmadas, a faixa líquida efetiva é

$$
\underline P_t^{\text{eff}}=\max(\underline P_t^{\text{lim}},P_t^{\text{req}}-\varepsilon^{\text{P}}),\qquad
\overline P_t^{\text{eff}}=\min(\overline P_t^{\text{lim}},P_t^{\text{req}}+\varepsilon^{\text{P}}).
$$

Se a interseção for vazia ou o LP for inviável, priorizar física e C. Registrar o desvio, avisar o comprador e replanejar as obrigações restantes. Para uma única obrigação conflitante, minimizar primeiro a distância ao alvo dentro da faixa viável e depois o custo econômico.

### Verificação da política congelada

Conservar `radial()` e as cinco coordenadas atuais do ator. Conferir os invariantes abaixo sem acrescentar outra projeção.

$$
p_{j,t}^{\text{cmd}}=\frac{P_t^{\text{base}}}{3}+\Delta p_{j,t},\quad
\sum_{j\in\mathcal J}\Delta p_{j,t}=0,\quad
(p_{j,t}^{\text{cmd}})^2+(q_{j,t}^{\text{cmd}})^2\le(S^{\text{max}}/3)^2.
$$

Reproduzir a trajetória no [modelo físico Torch](../torch_environment/powerflow_torch_environment/elements.py). Para as três fases do BESS, usar os valores executados em kW e kvar.

$$
P_t^{\text{ch}}=\sum_j[p_{j,t}^{\text{exec}}]_+,\qquad
P_t^{\text{dis}}=\sum_j[-p_{j,t}^{\text{exec}}]_+,\qquad
P_t^{\text{exec}}=P_t^{\text{ch}}-P_t^{\text{dis}}.
$$

$$
\ell_t=2(1-\eta^{\text{inv}})\min(P_t^{\text{ch}},P_t^{\text{dis}})
+\frac{\ell^{\text{Q,rated}}}{3}\sum_j
\left(\frac{q_{j,t}^{\text{exec}}}{S^{\text{max}}/3}\right)^2.
$$

$$
E_{t+1}=E_t+\Delta t\left(\eta^{\text{ch}}[P_t^{\text{exec}}]_+
-\frac{[-P_t^{\text{exec}}]_+}{\eta^{\text{dis}}}-\ell_t\right).
$$

O parâmetro $\ell^{\text{Q,rated}}$ corresponde ao `q_loss_rated_kw` total. A divisão por três já ocorre no ambiente. Não dividir novamente `bess.q_loss`. Conferir limites agregados de carga e descarga e energia a cada passo.

O LP de P0 omite essas perdas adicionais. Antes do aceite, testar alternativa e referência em cópias independentes do simulador com previsões causais e política congelada. Para precificar o residual, recalcular $B$ nas duas trajetórias simuladas com os custos de energia, desgaste e valor terminal correspondentes. Não somar as perdas novamente como tarifa. Se a triagem falhar, reduzir a oferta e cotar de novo ou recusar. Identificar ofertas baseadas apenas no LP como estimativas sem verificação física.

**Teste.** Com P total zero, permitir transferência entre fases e Q sem mudar a soma. Verificar energia após vários passos. Testar duas pistas no mesmo instante com compromissos diferentes, mudança de C após aceite e retorno ao modo autônomo.

## P5 · Medição, liquidação e ganho

Separar corte físico, violação de C e erro de D. O campo `violation_kw` atual mede apenas C. Para D, comparar execução com o alvo congelado, mesmo após replanejamento.

$$
v_t^{\text{C}}=\max(0,\underline P_t^{\text{lim}}-P_t^{\text{exec}},P_t^{\text{exec}}-\overline P_t^{\text{lim}}),
\qquad e_t^{\text{D}}=P_t^{\text{exec}}-P_t^{\text{req}}.
$$

$$
v_t^{\text{D}}=[|e_t^{\text{D}}|-\varepsilon^{\text{P}}]_+,\qquad
E_o^{\text{deviation}}=\Delta t\sum_{t\in\mathcal W_o}v_t^{\text{D}}.
$$

Para redução, medir também a entrega relativa e a energia faltante. Excesso de redução pode violar uma faixa bilateral sem constituir déficit.

$$
R_t^{\text{delivered}}=P_t^{\text{ref}}-P_t^{\text{exec}},\qquad
E_o^{\text{shortfall}}=\Delta t\sum_{t\in\mathcal W_o}[R_t-R_t^{\text{delivered}}]_+.
$$

Liquidar no terminal do BESS. Conferir separadamente a entrega agregada no transformador. Usar a regra experimental abaixo somente após receber todas as amostras válidas.

$$
M_o^{\text{settled}}=
\begin{cases}
M_o^{\text{offer}} & \max_{t\in\mathcal W_o}v_t^{\text{D}}=0,\\
0 & \text{caso contrário}.
\end{cases}
$$

Leitura ausente gera pendência. Separar precisão numérica da tolerância contratual. O prestador confere o valor e registra no máximo uma transferência por pedido. A primeira regra remunera a entrega na janela. Reportar a recuperação separadamente.

$$
G_o=M_o^{\text{settled}}-(B_o^{\text{real}}-B^{\text{ref,real}}).
$$

Para $G_o$, simular a política autônoma com os mesmos dados exógenos realizados, informação causal, C e obrigações anteriores. Esta referência econômica posterior não substitui o perfil congelado para medir a entrega. Cancelar transferências internas no balanço coletivo.

**Teste.** Cobrir entrega dentro da tolerância, um passo fora, leitura ausente, liquidação duplicada e saldo negativo causado por erro de previsão.

## P6 · Exemplo de regressão de ponta a ponta

| Dado de teste | Resultado esperado |
|---|---|
| C de −40 a +10 kW, referência de +10 kW, redução de 30 kW | Alvo de −20 kW |
| Quatro passos de 15 minutos, tolerância de 0,5 kW | Faixa de −20,5 a −19,5 kW em cada passo |
| Execução de −20 kW constante | 20 kWh de descarga CA e 30 kWh de redução relativa |
| Custos simulados de 16,50 e 20,50 CHF, compensação de 4,50 CHF | Aceite se viável. Ganho de 0,50 CHF se os custos se confirmarem |
| Alterar apenas o último passo para −19 kW | Erro de +1 kW, desvio fora da faixa de 0,125 kWh, déficit bruto de 0,25 kWh e pagamento zero |

Usar uma trajetória sintética para testar a aritmética. No ensaio em malha fechada, obter a referência do MPC e escolher o SoC inicial e a carga de forma que o perfil seja viável. Rodar com MPC puro e MPC + SAC residual. Comparar potência, estado final, custo e tempo por cotação.

Reutilizar [test_controller_messages.py](../tests/test_controller_messages.py) e [test_dispatch_metrics.py](../tests/test_dispatch_metrics.py). Após cada incremento, executar `.venv\Scripts\python.exe -m unittest discover -s tests`. A negociação fica habilitada somente quando a cotação, o seguimento físico e a liquidação passarem juntos.
