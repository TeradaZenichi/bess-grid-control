# Interesses individuais e cooperação hierárquica

[Notação](notation.md) · [Contrato](hierarchical-control.md) · [Plano dos cinco artigos](papers/README.md)

**Pergunta experimental.** Quanto desempenho coletivo se perde quando cada participante protege seus interesses e quanto se recupera com negociação voluntária? Em J3, medir no transformador. Em J4, repetir entre nós e medir na subestação.

O stakeholder é quem arca com custos ou recebe benefícios. Um controlador representa seus interesses. Antes de simular, identificar quem possui cada ativo, paga cada medidor e responde por cada compromisso. Um mesmo titular pode operar vários ativos. O agregador pode representar usuários com direitos distintos.

## 1. Objetivos dos participantes

Cada participante $a\in\mathcal A$ escolhe uma trajetória viável para minimizar o custo líquido em CHF no horizonte de avaliação.

$$
\min_{o\in\mathcal O_a}\ J_{a,o}
= K_{a,o}+M_{a,o}^{\text{paid}}-M_{a,o}^{\text{received}}.
$$

$K$ reúne custos próprios antes das transferências pelo serviço. $M$ registra pagamentos pela flexibilidade. Um coordenador pode comprar flexibilidade dos recursos e vender um serviço agregado ao nível superior. A tabela omite os índices comuns $a,o$.

| Participante | Custo próprio $K$ | Decisão e compromissos |
|---|---|---|
| Proprietário do BESS · J1 | $C^{\text{energy}}+C^{\text{wear}}+C^{\text{terminal}}$ | Programar P total e redistribuir P/Q por fase. Respeitar SoC, potência, inversor e perdas. Avaliar VUF e orçamento de tensão separadamente |
| Produtor PV · C1 | $C^{\text{curt}}$ | Escolher curvas ou P/Q viáveis. Valorar geração cortada pelo valor perdido de venda ou autoconsumo |
| Operador EVSE e usuários · J2 | $C^{\text{charging}}+C^{\text{mobility}}$ | Programar recarga por sessão. Preservar energia prometida na partida. Medir déficit involuntário por usuário |
| Comunidade ou agregador · J3 | $C^{\text{meter}}+C^{\text{deviation}}$ | Selecionar ofertas compatíveis com o transformador e a recuperação. Incluir a fatura local apenas quando for de sua responsabilidade |
| Distribuidora · J4 | $C^{\text{loss}}+C^{\text{deviation}}$ | Repartir o esforço entre nós respeitando tensão, corrente e capacidade da subestação. Incluir perdas apenas se ainda não liquidadas na energia |
| Operador externo opcional | $C^{\text{shortfall}}$ | Valorar a parcela de serviço não entregue. No primeiro ensaio, um roteiro fixa o pedido e mede o erro, sem otimizar outro agente |

Limites físicos e compromissos firmes restringem as alternativas. Um pagamento alto não autoriza violá-los. Usar termos de mobilidade, desvio e déficit em CHF apenas quando houver uma regra de valoração declarada. Caso contrário, reportar kWh, kW e violações separadamente. Registrar inviabilidade quando nem a referência puder atender ao compromisso.

**Fronteira contábil.** Para o resultado coletivo, liquidar energia uma vez na fronteira escolhida e adicionar apenas custos reais ainda não incluídos. Se o corte PV já reduziu a receita de exportação, não somar essa perda novamente. Cancelar transferências entre participantes internos e mostrar separadamente pagamentos que cruzam a fronteira. Somar as faturas de T4 e da subestação duplicaria energia.

## 2. Custo de oportunidade e aceite

1. Simular a política autônoma sob C, mantendo os compromissos anteriores. Repetir com a opção $o$ a partir do mesmo estado, previsões, tarifas e horizonte. Incluir recuperação e aplicar o mesmo ajuste terminal.
2. Calcular o custo incremental antes da remuneração pelo novo serviço. Para um intermediário, incluir os pagamentos adicionais que ele precisa fazer aos provedores e descontar receitas anteriores preservadas em cada alternativa.

$$
C_{a,o}^{\text{opp}}=B_{a,o}-B_a^{\text{ref}},
\qquad M_{a,o}^{\text{min}}=\max(0,C_{a,o}^{\text{opp}}).
$$

$B$ é o custo líquido excluindo apenas a receita do novo pedido. Para um dispositivo sem outras transferências, $B=K$. O valor é relativo à política de referência escolhida. Uma opção mais barata tem custo incremental negativo e pode ser aceita sem remuneração.

3. Na regra inicial, aceitar uma opção viável se o pagamento proposto $M_{a,o}^{\text{offer}}$ cobrir $M_{a,o}^{\text{min}}$. Caso contrário, recusar ou propor outro perfil ou valor. O custo privado, o preço pedido e o pagamento realizado podem diferir.
4. Após a recuperação, repetir a referência com os mesmos dados exógenos realizados e a mesma informação causal. Calcular o ganho individual $G_{a,o}=M_{a,o}^{\text{settled}}-(B_{a,o}^{\text{real}}-B_a^{\text{ref,real}})$. Reportar também casos com ganho negativo após aceite.

**Exemplo ilustrativo.** Para reduzir 50 kW durante uma hora, o nó seleciona uma oferta de descarga de 30 kW por 4 CHF e outra de adiamento de 20 kW por 3 CHF. O EVSE verifica a recuperação de 20 kWh antes das partidas. Se o nó receber 9 CHF pela entrega integral e não tiver outros custos incrementais, seu saldo será 2 CHF. Os 7 CHF pagos aos dispositivos são transferências internas à comunidade. A entrega depende da medição no transformador.

**Em J1**, comparar a operação com serviço de balanceamento ao MPC econômico sob os mesmos limites. O resultado estima o custo incremental em T4. Interpretá-lo como compensação do proprietário exige que ele arque com essa conta e com o desgaste. A negociação começa em J3.

## 3. Três cenários de cooperação

| Cenário | Quem decide | Regra de participação |
|---|---|---|
| S1 · Cooperative | Operador comum seleciona perfis viáveis para minimizar o custo coletivo sob a meta de serviço | Preserva compromissos individuais. Pode repartir custos de forma desigual. Registrar o saldo de cada recurso |
| S2 · Self-interested | Cada agente segue sua política autônoma sob C | Sem D. Medir quanto do pedido externo é atendido espontaneamente |
| S3 · Negotiated cooperation | Coordenador escolhe ofertas confirmadas sob C + D | Cada participante pode recusar. Repetir com pagamento zero e com compensação para separar o efeito da comunicação do incentivo |

Em [N6](papers/j3-node.md), congelar políticas locais e repetir os mesmos perfis, estados iniciais, sementes, limites C, pedidos e prazos. Em S1 e S3 usar o mesmo catálogo físico e método de alocação. Em S2 manter o pedido como referência de avaliação. Impedir que C seja apertado para forçar um serviço voluntário.

Comparar primeiro segurança, compromissos e déficit de entrega. Para serviço equivalente, comparar custo coletivo, perdas, recuperação, pior saldo individual e fração de participantes prejudicados. Medir a perda de S2 frente a S1 e o ganho de S3 frente a S2 em cada métrica. S1 é uma referência cooperativa com informação limitada. Manter o despacho centralizado como comparação adicional.
