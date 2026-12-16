# J3 · Coordenação de recursos em um nó

Artigo de revista · Projeto futuro · [Índice de publicações](README.md) · [Treinamento e conflitos](../hierarchical-training.md)

**Título provisório** — *Hierarchical Coordination of Heterogeneous Distributed Energy Resources Through Flexibility-Based Service Allocation*

**Pergunta.** O que o coordenador precisa saber sobre cada recurso para entregar um serviço no transformador sem violar compromissos locais nem deslocar o problema para o intervalo seguinte?

## Contribuições propostas

1. Coordenar controladores heterogêneos e congelados através de ofertas de serviço, distinguindo o pedido ao recurso da entrega medida no transformador.
2. Isolar o benefício de informar duração, recuperação e custo de oportunidade do benefício de aprender uma política de alocação.
3. Construir uma oferta agregada com uma alocação interna conhecida e identificar os serviços que ainda exigem intervenção local ou informação adicional.

## Integração e responsabilidade

| Entrada | Capacidade inicial | Verificação antes de prometer o serviço |
|---|---|---|
| [J1 · BESS](j1-bess.md) | Operação autônoma, faixa de P total, SoC, potência base e execução por fase | Acrescentar ofertas com custo de oportunidade e recuperação. Validar seguimento e reserva antes de assumir compromissos firmes |
| [J2 · EVSE](j2-ev.md) | Perfis agregados de recarga e recuperação | Testar energia por prazo, fase e alocação por sessão |
| [C1 · PV](c1-pv.md) | Curvas validadas e pares P/Q sob previsão | Confirmar capacidade, corte permitido e variação da geração |

Criar um cenário derivado com os três controles disponíveis. Usar T4 como primeiro nó. O medidor de baixa tensão já contém o efeito dos recursos. Para formar a previsão, decompor a carga restante e reintroduzir cada plano uma única vez. Validar o fluxo e medir o resultado no terminal correto. Não usar tensões internas como entradas se forem reservadas à avaliação.

O nó traduz os limites do transformador em faixas locais (C), considerando cargas, geração, perdas e fases. Quando precisar de uma entrega específica, solicita ofertas (D) e confirma o serviço agregado após obter os aceites locais.

Começar com um operador comum e compromissos explícitos. Um emissor externo simula os pedidos da rede. Treinar apenas o coordenador quando a variante usar RL. Cada agente mantém seu SoC, energia pendente e histórico ao longo da simulação. Em uma segunda rodada, trocar um parceiro por outra versão congelada para medir dependência entre políticas.

## Experimentos e figuras

| Ensaio | Comparação controlada | Resultado |
|---|---|---|
| N1 · Conflitos | Tarifas comuns, excedente solar limitado, saída próxima de EV e fase congestionada. Repetir com e sem coordenação | Identificar quem cedeu flexibilidade, custo adicional e eventual novo pico |
| N2 · Informação | Mesmo otimizador com preço, referência de potência, limites isolados (C) e limites com negociação de trajetórias e recuperação (C + D). Fixar sensores e previsões | Relação entre informação transmitida, pedidos realizáveis, recusas e falhas após aceite |
| N3 · Método | Mesmo catálogo com regra de prioridade, MPC nodal e RL. Adicionar despacho conjunto com acesso às decisões individuais | Separar perdas pela agregação de perdas pela escolha do coordenador |
| N4 · Robustez | Recusa do recurso, mudança de parceiro, saída antecipada, previsão PV incorreta, atraso ou perda de mensagem | Tempo de recuperação, déficit, oscilação de comandos e contingência acionada |
| N5 · Supervisão opcional | MPC direto e LLM com o mesmo MPC. Fornecer objetivos estruturados e depois pedidos textuais novos | Identificar ganhos de interpretação, planos rejeitados, chamadas de ferramentas e latência |

Medir o custo do nó, desgaste, excesso de tensão, VUF, corrente máxima e duração de sobrecarga por fase, corte PV, energia faltante por veículo e erro de entrega. Incluir os passos posteriores ao serviço. Um pedido atendido pelos dispositivos pode falhar no medidor por erro na previsão da carga restante. Mostrar ambos os resultados.

**Diagnóstico.** Se o despacho conjunto atender a um pedido e o MPC sobre ofertas não conseguir, verificar quais opções a interface omitiu. Se o MPC sobre ofertas conseguir e o RL falhar, revisar o treino. Se nenhum método encontrar solução, examinar a viabilidade e os limites dos modelos antes de atribuir a falha aos agentes.

## Entrega para J4

Cada oferta do nó identifica medidor, mapeamento de fases, trajetória de P/Q, custo incremental, validade, compromissos e incerteza. Arquivar internamente os perfis escolhidos, a resposta de cada dispositivo e a entrega medida. Publicar ao nível superior apenas o agregado necessário para a decisão.

**Critério de conclusão.** Reproduzir a desagregação de um aceite e explicar a diferença entre o previsto e o medido. Comparar com a [coordenação de baterias e veículos para balanceamento e redução de pico](https://www.sciencedirect.com/science/article/pii/S0378779622003042). O efeito de compartilhar capacidade entre transformadores fica para [J4](j4-network.md).
