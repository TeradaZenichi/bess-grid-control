# J2 · Agregador de recarga sob incerteza

Artigo de revista · Projeto futuro · [Índice de publicações](README.md) · [Dados de recarga](../ev-support.md)

**Título provisório** — *Flexibility-Aware Control of Electric Vehicle Charging Aggregators Under Uncertain Mobility and Grid Constraints*

**Pergunta.** Quanta carga pode ser adiada e recuperada antes da partida dos veículos quando o agregador conhece apenas as sessões presentes e informações imperfeitas sobre as saídas?

**Interesses dos usuários e do operador.** O operador pode reduzir custos adiando a recarga, mas cada usuário precisa de energia até a partida. Comparar com a recarga autônoma sob os mesmos limites. Reportar a distribuição do custo e do déficit por sessão e quantos usuários ficaram em pior situação mesmo quando o custo agregado caiu.

## Contribuições propostas

1. Representar a flexibilidade por trajetórias que incluam redução, recuperação e energia inadiável por prazo, conservando a possibilidade de alocação por veículo.
2. Quantificar a diferença entre flexibilidade tecnicamente disponível, flexibilidade oferecida e serviço efetivamente prestado sob incerteza.
3. Avaliar o custo da flexibilidade para os usuários, incluindo os mais afetados. Um pequeno déficit agregado pode esconder falhas graves em poucas sessões.

## Formulação e dados

Iniciar sem V2G. Cada sessão tem instante de conexão, energia requerida, limite de potência, eficiência, fases e informação disponível sobre a partida. Identificar quais campos são declarados pelo usuário, quais são estimados e quais existem somente para avaliação posterior. Conferir a origem e a cobertura dos [dados EV](../ev-support.md) antes de definir os cortes temporais. Não tratar a energia final medida ou o horário real de desconexão como conhecidos na chegada sem uma hipótese explícita.

A ação local distribui a potência entre sessões respeitando limites individuais e compartilhados por carregador e fase. Manter a energia acumulada por veículo nas mudanças de dia. Separar sessões entre partições sem usar o futuro de uma sessão para ajustar o previsor. Definir o tratamento das sessões ainda abertas ao final de cada janela.

Começar com escalonamento por prazo e MPC de horizonte móvel. Comparar uma política aprendida para escolher a flexibilidade ofertada ou o escalonamento, indicando qual decisão foi delegada. Manter a mesma verificação de viabilidade em todas as alternativas. Usar partida real conhecida apenas como referência adicional.

## Experimentos e figuras

| Ensaio | Manipulação | Evidência |
|---|---|---|
| E1 · Necessidade de coordenação | Recarga imediata, menor tarifa, primeiro prazo e MPC. Variar simultaneidade de chegadas | Perfil de pico, custo, energia entregue e fração de usuários com déficit |
| E2 · Informação | Prazo declarado, estimado, saída antecipada e previsão perfeita identificada separadamente | Curva de energia adiável versus probabilidade observada de déficit por sessão |
| E3 · Serviço externo | Variar duração, intensidade e antecedência de pedidos de redução. Incluir pedidos sobrepostos e inviáveis | Aceites, recusas, erro de entrega, energia recuperada e novo pico até o último prazo |
| E4 · Representação | Limites instantâneos, orçamento agregado de energia e perfis com recuperação e prazos | Quantidade de perfis aceitos sem alocação individual viável e oportunidades recusadas |
| E5 · Generalização | Variar parceiros congelados, composição das sessões e padrão semanal. Comparar política aprendida e MPC | Robustez, tempo de decisão, custo e distribuição do déficit por grupos de usuários |

Classificar o déficit em três parcelas por simulações pareadas. Primeiro medir o mínimo inevitável mesmo com informação perfeita e sem pedido. Depois medir a diferença da política causal sem pedido. Por fim medir o efeito incremental do pedido com a mesma política e as mesmas sessões. Reportar diferenças com sinal e distinguir energia CA de energia entregue à bateria do veículo.

## Entrega para J3

Publicar uma oferta por fase com consumo de referência, redução possível, recuperação necessária, prazos e incerteza. Conservar internamente uma alocação demonstrável por sessão, sem enviar identificadores de usuários ao nó. Uma redução de 10 kW por 15 minutos desloca 2,5 kWh CA. O relatório deve mostrar se, quando e a que custo foram recuperados.

**Critério de conclusão.** Cada aceite precisa de uma programação viável com a informação disponível na decisão. Publicar o desempenho realizado quando a previsão falha. Comparar com as formulações de [flexibilidade agregada](https://arxiv.org/abs/2306.16824) e [requisitos incertos](https://arxiv.org/abs/2405.08232). A repartição de capacidade entre agregador, BESS e PV será estudada em [J3](j3-node.md).
