# Notação comum a J1, J2, C1, J3 e J4

[Plano dos artigos](papers/README.md) · [Contrato e diagrama](hierarchical-control.md) · [Modelo elétrico e MPC](grid-baselines.md)

## 1. Como ler os símbolos

Subscritos identificam elementos de conjuntos. A ordem é nó, dispositivo, sessão, fase e tempo. Omitir índices fixos pelo contexto. Em uma linha do diagrama, a conexão já identifica os agentes. Sobrescritos descritivos usam $\text{texto}$ em fonte reta, como em $p_{d,j,t}^{\text{exec}}$. Expoentes numéricos continuam indicando operações matemáticas.

| Índice | Conjunto | Significado |
|---|---|---|
| $t\in\mathcal T$ | Passos de operação | Início do intervalo de duração $\Delta t$ em horas |
| $k\in\mathcal K=\{0,\ldots,H-1\}$ | Horizonte do MPC | Deslocamento a partir de $t$ em um plano de $H$ passos |
| $n\in\mathcal N$ | Nós coordenados | Área atrás de um transformador |
| $b\in\mathcal B_n$ | Barras do nó | Inclui a barra de baixa tensão e as barras dos alimentadores |
| $j\in\mathcal J=\{a,b,c\}$ | Fases | Usar apenas as fases conectadas, na ordem declarada |
| $i\in\mathcal I_n$ | Pontos elétricos | Par barra e fase $(b,j)$ |
| $d\in\mathcal D_n$ | Recursos locais | BESS, inversor PV ou agregador EVSE |
| $s\in\mathcal S_d$ | Sessões de recarga | Veículo conectado ao agregador durante uma sessão |
| $o\in\mathcal O$ | Alternativas de uma oferta | Trajetória completa identificada por opção |

No [modelo original](grid-baselines.md), $\mathcal N$ reúne as barras de T4 e $n$ indica o comprimento do horizonte. Para distinguir nós de barras em J4, escrever $\mathcal B_n$ para essas barras e $H$ para o horizonte. Em J1, $n$ fica fixo em T4. Esta convenção editorial preserva os nomes dos campos do código.

## 2. Grandezas físicas

| Símbolo | Nome em inglês | Unidade e convenção |
|---|---|---|
| $p_{j,t},q_{j,t}$ | Phase active and reactive power | kW positivos para consumo ou carga, kvar positivos para injeção capacitiva |
| $P_t,Q_t$ | Total active and reactive power | Soma algébrica das fases da mesma conexão, em kW e kvar |
| $L_{n,t}$ | Idle net load | kW no medidor do nó com a bateria ociosa |
| $V_{i,t},I_{j,t},\text{VUF}_{b,t}$ | Voltage, current, voltage unbalance factor | pu, A e % |
| $E_{d,t},\text{SoC}_{d,t}$ | Stored energy, state of charge | kWh nas células e fração entre 0 e 1 no início do passo |
| $\eta^{\text{ch}},\eta^{\text{dis}},\eta^{\text{inv}}$ | Charge, discharge and inverter efficiency | Correspondem às três eficiências do modelo da bateria |
| $\ell_t$ | Loss power | kW de perdas adicionais do inversor e do elo CC |

Medir no terminal CA do dispositivo, no lado de baixa tensão do transformador ou na subestação, conforme a conexão. Na convenção do contrato, inverter o sinal do Q de importação do medidor. A potência medida no nó já inclui os dispositivos.

## 3. Contrato entre níveis

| Mensagem | Símbolos | Interpretação |
|---|---|---|
| C · limits | $\underline P_t^{\text{lim}},\overline P_t^{\text{lim}}$ | Piso e teto externos de P total em kW. Em J1 correspondem a p_min_kw e p_max_kw |
| status | $\underline P_t^{\text{feas}},\overline P_t^{\text{feas}}$ | Extremos viáveis no próximo passo com Q nulo, após considerar limites vigentes |
| D · offer | $\mathcal F_t,P_t^{\text{ref}},Q_t^{\text{ref}}$ | Catálogo de trajetórias viáveis e operação de referência sob C, antes de aceitar o serviço |
| D · request | $P_t^{\text{req}},Q_t^{\text{req}}$ | Alvos absolutos de intercâmbio. Uma redução positiva $R_t$ em kW pede $P_t^{\text{req}}=P_t^{\text{ref}}-R_t$ |
| D · response | $\sigma_t$ | Aceite, recusa ou contraproposta para a solicitação identificada |
| report | $p_{j,t}^{\text{exec}},q_{j,t}^{\text{exec}}$ | Potência executada por fase no dispositivo. Totais usam letras maiúsculas |
| report | $P_t^{\text{meas}},Q_t^{\text{meas}}$ | Intercâmbio medido no transformador ou na subestação |

O intervalo $\mathcal W\subseteq\mathcal T$ acompanha cada limite ou pedido. Inclui o início e exclui o fim. No caso de 15 minutos, quatro passos valem uma hora. Informar separadamente a validade da oferta e as tolerâncias $\varepsilon^{\text{P}}$ em kW e $\varepsilon^{\text{Q}}$ em kvar. Um pedido só gera compromisso após confirmação. Para perfis por fase usar $p_{j,t}^{\text{req}},q_{j,t}^{\text{req}}$.

## 4. Interesses e decisões locais

Em [cooperação e negociação](stakeholders.md), $a\in\mathcal A$ identifica o participante econômico e $o\in\mathcal O_a$ uma opção disponível a ele. O índice $d$ continua identificando o dispositivo. Omitir $a$ quando o titular estiver fixado pela conexão.

| Símbolo | Nome em inglês | Significado em CHF por trajetória |
|---|---|---|
| $J_{a,o},K_{a,o}$ | Net cost, own cost | Objetivo líquido e custo próprio antes dos pagamentos por serviços |
| $M_{a,o}^{\text{paid}},M_{a,o}^{\text{received}}$ | Payments made and received | Transferências de saída e entrada |
| $B_{a,o},B_a^{\text{ref}}$ | Cost before new compensation, reference cost | Custos da opção e da operação autônoma sem receita do novo pedido |
| $C_{a,o}^{\text{opp}},M_{a,o}^{\text{min}}$ | Opportunity cost, minimum compensation | Diferença de custos e piso privado de remuneração |
| $M_{a,o}^{\text{ask}},M_{a,o}^{\text{offer}}$ | Asking price, proposed payment | Valor pedido pelo prestador e valor proposto pelo comprador |
| $M_{a,o}^{\text{settled}},G_{a,o}$ | Settled payment, realized gain | Pagamento liquidado e ganho frente à referência realizada |

O qualificador $\text{real}$ identifica uma avaliação com dados realizados. O preço por kWh e o pagamento total por perfil têm unidades diferentes.

| Artigo | Símbolos | Uso |
|---|---|---|
| J1 · BESS | $P_t^{\text{base}},\Delta p_{j,t},q_{j,t}^{\text{cmd}}$ | Potência do MPC sob C, redistribuição ativa com soma zero e comando reativo. A base do MPC pode diferir da referência de uma oferta |
| C1 · PV | $G_t^{\text{avail}},E^{\text{curt}}$ | Geração disponível como magnitude positiva em kW e energia cortada em kWh no intervalo. Um teto de exportação de 8 kW impõe $\underline P_t^{\text{lim}}=-8$ kW |
| J2 · EVSE | $E_s^{\text{req}},t_s^{\text{dep}},E_s^{\text{def}}$ | Energia solicitada, instante de partida e déficit de energia da sessão em kWh |
| J2 e J3 | $E^{\text{rec}},T^{\text{rec}}$ | Energia CA a recuperar em kWh e prazo de recuperação em horas após o serviço |
| J3 e J4 | $C_o^{\text{opp}}$ | Custo incremental da opção em CHF frente à referência sob os mesmos limites, incluindo recuperação e antes de pagamentos |
| J4 · Rede | $P_t^{\text{meas}}-P_t^{\text{req}}$ | Desvio em kW na subestação. Avaliar também Q quando contratado |

Usar $\pi_t^{\text{buy}},\pi_t^{\text{sell}}$ para tarifas de compra e venda em CHF/kWh e $\pi_t^{\text{svc}}$ para remuneração opcional por kWh de serviço ativo. Reservar $\lambda$ para o multiplicador do CMDP e $\lambda^{\text{V}},\lambda^{\text{U}},\lambda^{\text{I}}$ para pesos do MPC. C e D em nomes de mensagens indicam modalidades do contrato. No modelo físico, escrever $P_t^{\text{ch}},P_t^{\text{dis}}$ para as somas de carga e descarga antes designadas por $C,D$.

## 5. Informação e GEE nos coordenadores

| Símbolo | Nome em inglês | Convenção |
|---|---|---|
| $r\in\{\text{I1},\text{I2},\text{I3},\text{I4}\}$ | Information profile | Perfil de acesso autorizado na conexão |
| $\mathcal H_{a,r,t}$ | Visible history | Histórico disponível ao participante $a$ até $t$ sob o perfil $r$ |
| $\rho_t^{\text{grid}}$ | Grid carbon intensity | kg CO₂e/kWh importado |
| $\widehat\rho_{t+k\mid t}^{\text{grid}}$ | Carbon intensity forecast | Previsão para $t+k$ conhecida em $t$ |
| $G^{\text{op}},G^{\text{ref}},\Delta G$ | Operational emissions, baseline, reduction | kg CO₂e na mesma janela e fronteira. Redução positiva quando a referência emite mais |
| $\widehat G_{n,o}^{\text{op}}$ | Forecast operational emissions | kg CO₂e previstos no nó para a opção considerada. Omitir o nó na subestação |
| $\pi^{\text{carbon}},B^{\text{carbon}}$ | Carbon price, emissions budget | CHF/kg CO₂e e kg CO₂e por janela |
| $J_{n,o}^{\text{env}}$ | Carbon-aware objective | Custo líquido do nó mais o peso monetário das emissões previstas, em CHF |

No [protocolo ambiental](privacy-emissions.md), o acento circunflexo indica previsão. O ganho financeiro $G_{a,o}$ permanece em CHF e a geração disponível $G_t^{\text{avail}}$ em kW. Identificar sempre as emissões pelo qualificador ou pela diferença $\Delta G$.
