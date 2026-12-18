# Coordenação hierárquica — evidências e plano experimental

16/12/2026 · [Contrato proposto](hierarchical-control.md) · [Treinamento, conflitos e LLMs](hierarchical-training.md) · [Controladores](controllers.md) · [Referências de rede](grid-baselines.md)

**Pergunta central.** Quanta informação sobre flexibilidade precisa subir na hierarquia para que uma diretiva simples produza o serviço desejado no medidor certo, sem transferir violações para outras fases, outros nós ou horários futuros?

Esta é uma revisão direcionada para decisões de projeto. Inclui trabalhos publicados, versões abertas de manuscritos e documentação técnica. Não estabelece prioridade científica ou conformidade com normas. Antes de escrever o artigo, conferir as versões finais, comparar hipóteses e ampliar a busca por resultados concorrentes.

## 1. O que a literatura sustenta

| Parte do contrato | Evidência encontrada | Limite da evidência e teste proposto |
|---|---|---|
| Uma interface para recurso e agregado | O [COMMELEC, parte I](https://www.sciencedirect.com/science/article/pii/S0378779615000905) representa recursos e subsistemas por capacidade P/Q, custo e incerteza de execução. A [demonstração da EPFL](https://www.epfl.ch/labs/desl/commelec-demo-experimental-validation/) mostra o controle de recursos reais em microrrede. | É o precedente mais próximo. Reutilizar a ideia de composição e comparar referências explícitas com a escolha de serviços locais. O protocolo de cinco mensagens e os especialistas deste projeto são propostas nossas. |
| Coordenador da rede e coordenadores de áreas | [Zhou et al., Multi-Level Optimal Power Flow Solver](https://arxiv.org/abs/2003.00333) exploram a estrutura de uma rede multifásica radial para dividir um OPF entre áreas e subáreas. | Sustenta a decomposição elétrica. Um transformador por agente, agentes aprendidos e uma única rodada de comunicação precisam de avaliação própria. Comparar com OPF central sob a mesma informação. |
| Oferta de flexibilidade ao longo do tempo | [Cui, Zamzam e Bernstein](https://ieeexplore.ieee.org/document/9295337/) constroem uma aproximação interna de trajetórias agregadas na subestação, incluindo incerteza e restrições da rede. [Li et al.](https://arxiv.org/abs/2012.11261) estudam a comunicação de flexibilidade em tempo real entre agregador e operador. | Há suporte para representar memória e desagregação. Um catálogo finito de perfis P/Q por fase é uma simplificação nossa. Medir a parcela de oportunidades perdidas e as ofertas aceitas que falham. |
| Envelope trifásico e desequilíbrio | [Robust Operating Envelopes with Phase Unbalance Constraints](https://ieeexplore.ieee.org/document/10372617/) incorpora magnitude e desequilíbrio de tensão ao cálculo de envelopes. | Evitar tratar máximos independentes como simultaneamente disponíveis. Reavaliar combinações no fluxo trifásico e medir violações sob erros de previsão. Uma garantia do modelo de cálculo não se transfere automaticamente ao OpenDSS. |
| Preços como diretiva | [Zhou et al., An Incentive-Based Online Optimization Framework](https://arxiv.org/abs/1705.01482) usam incentivos e realimentação das tensões para coordenar operador e proprietários de recursos. | Um preço uniforme fixo não reproduz o algoritmo do artigo. Comparar tarifa comum, preço local atualizado e limites explícitos no pico de recarga. |
| BESS como serviço de balanceamento | [Battery Storage System as Power Unbalance Redistributor](https://repository.tudelft.nl/record/uuid%3A25471cab-7d6b-4617-9a84-c82cc4040427) estuda redistribuição de potência com conversor de três braços e quatro fios. | A capacidade depende da topologia do conversor. Verificar limites de fase, neutro quando modelado, perdas e SoC. A referência não valida os coeficientes de perdas do 5bus_v3 nem a autorização para operar com qualquer desequilíbrio. |
| Controle residual e informação local | [Liu et al.](https://arxiv.org/abs/2408.06790) combinam otimização aproximada e correção aprendida em Volt/Var. [Bouchkati et al.](https://arxiv.org/abs/2506.19353) investigam controle residual com observação parcial em inversores PV. | Precedente para a arquitetura. A extensão a uma bateria com SoC compartilhado e serviço por fase é uma hipótese. Comparar MPC sozinho, correção por regra e correção aprendida com os mesmos sensores. |
| Objetivo condicionado a uma restrição | [Achiam et al., Constrained Policy Optimization](https://arxiv.org/abs/1705.10528) distinguem retorno de recompensa e custos sujeitos a restrições em aprendizado por reforço. | O projeto usa SAC com multiplicador adaptativo, um algoritmo diferente. Separar orçamento médio de tensão, pior violação e fração de intervalos fora da banda. Testar se a restrição continua atendida após trocar de especialista. |
| Flexibilidade EVSE | [Mukhi e Abate](https://arxiv.org/abs/2306.16824) caracterizam a flexibilidade agregada de veículos. [Mukhi et al.](https://arxiv.org/abs/2405.08232) estendem o problema a requisitos incertos de recarga. | Sustenta tratar sequências de recarga e incerteza. Avaliar energia entregue até a saída, adiamento recuperável e pico posterior. Não prometer uma probabilidade de entrega sem validar o modelo de incerteza. |
| Controle PV | [Dall’Anese et al.](https://arxiv.org/abs/1307.3751) tratam despacho conjunto de potência ativa e reativa de inversores. A [formulação sob incerteza](https://arxiv.org/abs/1407.0597) considera erros na previsão fotovoltaica. | Medir o custo do corte e a margem de Q sob geração variável. O cenário original permanece com PV fixo. Criar um cenário próprio se forem liberados novos controles. |
| Eventos, intervalos e relatórios | A [especificação OpenADR](https://www.openadr.org/specification) e o [relatório de implementação da OpenADR Alliance](https://www.openadr.org/assets/Cactus_OpenADR_Alliance_Report_final_EN.pdf) fornecem exemplos de eventos e relatórios. | São referências de interoperabilidade. IDs, prazo, contraproposta, contingência e formato JSON do projeto são decisões experimentais. Testar mensagens repetidas, atrasadas e expiradas antes de planejar um adaptador externo. |

### O que precisa ser defendido como contribuição

A composição hierárquica já possui precedentes. A hipótese a testar é se agentes autônomos com medições da borda conseguem respeitar limites externos (C) e quanto a negociação de trajetórias (D) acrescenta em energia e qualidade trifásica. É preciso quantificar o ganho em relação a enviar apenas preço ou potência, e o custo de limitar a informação em relação à coordenação centralizada.

## 2. Plano de implementação por trabalho

### Etapa 0 — Fixar o contrato antes de treinar

1. Construir uma linha do tempo com observação pré-ação, previsão emitida, oferta, pedido, aceite, ação proposta, ação executada e leitura posterior. Testar a passagem de dia, horário de verão, expiração e repetição de mensagens.
2. Confirmar sinais com três ensaios isolados de carga, descarga e injeção de Q. Avaliar no terminal e no medidor. Comparar os dois ambientes com a mesma sequência de ações, incluindo SoC nos limites e transferência entre fases.
3. Rever causalidade do estimador em [replay.py](../controllers/mpc/replay.py) e a origem dos caches antes de produzir referências. Verificar se alterar o ano de teste modifica o ajuste de treino. Recalcular o orçamento com o MPC econômico no 5bus_v3 após essas verificações. Não transportar o número do piloto 5bus_v2.
4. Fixar versões do cenário, previsão, pesos, medidores e política de contingência. Definir o que o ator vê e quais variáveis ficam restritas ao avaliador.

**Critério de passagem.** Uma execução pode ser reproduzida a partir das mensagens e estados iniciais. Nenhuma amostra futura afeta uma decisão anterior com o previsor congelado. Os testes distinguem pedido, aceite e ação executada.

### Planos individuais

O [índice dos cinco artigos](papers/README.md) apresenta as dependências e delimita as contribuições. Os desenhos experimentais e critérios de conclusão ficam em arquivos separados.

- **Neste repositório** — [J1 · BESS trifásica, operação autônoma e preparação para integração](papers/j1-bess.md).
- **Demais projetos** — [C1 · Volt-Var e Volt-Watt para PV](papers/c1-pv.md), [J2 · Agregador EV](papers/j2-ev.md), [J3 · Coordenação nodal](papers/j3-node.md) e [J4 · Coordenação da rede](papers/j4-network.md).

## 3. Protocolo comum de avaliação

- Treinar nos blocos de 2023 e selecionar nas semanas de validação de 2023. Congelar diretrizes, tolerâncias e critérios antes da comparação anual contínua de 2024. Registrar consultas anteriores ao ano nos pilotos. Para uma alegação de teste totalmente inédito, reservar outro conjunto independente.
- Usar as mesmas realizações exógenas e os mesmos pedidos nas comparações pareadas. Para políticas aprendidas, planejar pelo menos cinco sementes e publicar os resultados individuais e a dispersão. Separar sementes de treino de sementes de cenários.
- Medir o erro de entrega contra o compromisso aceito e também contra a solicitação original. Reportar número de pedidos, aceites, recusas, contrapropostas, falhas e duração. Um controlador que recusa tudo não deve parecer bem-sucedido.
- Para P, calcular MAE em kW, erro máximo e soma de |P executado − P comprometido| vezes dt em kWh. Para Q, usar kvar e kvar.h. Nos serviços por fase, registrar também o pior erro de fase. Para metas de qualidade, publicar a métrica física no escopo solicitado.
- Calcular custo incremental por simulações pareadas a partir do mesmo estado inicial, com o mesmo horizonte e ajuste final de energia. Observar o período de recuperação. Em campo, distinguir estimativa contrafactual de medição direta.
- Somar energia e desgaste uma vez. Separar custo real de incentivos internos. Registrar excesso acumulado, tempo fora do limite e pior valor. O custo combinado é complementar à métrica do especialista.
- Para comparar controladores, separar medições da bateria e do transformador, informação estimada e informação perfeita do interior da rede. Em J1, seguir o [protocolo de validação cruzada](papers/j1-validacao.md) com controle em malha fechada no Torch e reprodução dos comandos no OpenDSS.

## 4. Decisões a registrar antes do primeiro ensaio

| Decisão | Ponto de partida proposto | Quando rever |
|---|---|---|
| Integração inicial | J1 opera autonomamente e testa C para P total do BESS | J3 acrescenta D com ofertas, confirmação e recuperação |
| Comunicação | Uma rodada a cada 15 minutos, com tempo de cálculo registrado | Se atrasos e renegociação forem relevantes |
| Oferta | Referência e poucas alternativas completas | Se o catálogo rejeitar muitos pedidos viáveis frente ao otimizador conjunto |
| Responsabilidade por tensão interna | Avaliador mede, agente estima com informação da borda | Quando houver telemetria interna com atraso conhecido |
| Priorização | Respeitar viabilidade física, contratos aceitos e limites da conexão antes de otimizar custo | Se conflitos exigirem regras explícitas de curta duração ou repartição de perdas |
| Escolha de tecnologia | Dicionários e faixas temporárias por roteiro no artigo 1 | Após validar as mensagens, avaliar adaptadores e necessidade de padrões externos |
