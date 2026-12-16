# Treinamento hierárquico, conflitos e coordenação com LLMs

Proposta de pesquisa · 16/12/2026 · [Contrato de interação](hierarchical-control.md) · [Plano experimental](hierarchical-validation.md)

**Recomendação inicial.** Treinar cada dispositivo em cenários com outros controladores, congelar as políticas locais e ensinar o coordenador do nó a distribuir serviços. Em seguida, congelar os nós e repetir o processo na rede. Usar MPC nodal e OPF de rede como primeiras referências. Avaliar um modelo de linguagem (LLM) como supervisor de cada coordenador, mantendo os mesmos dispositivos e verificadores.

Queremos descobrir em quais conflitos basta mudar a diretiva do nível superior e em quais é preciso mudar o comportamento ou a informação de um agente local. O único dispositivo sob controle no primeiro artigo é a bateria. As etapas com EVSE, PV controlável, vários nós e LLMs são propostas para trabalhos futuros.

## 1. O que o coordenador pode aprender

No instante t, cada agente local oferece alternativas a partir de sua observação e dos compromissos vigentes. O coordenador escolhe um pedido por recurso. O recurso pode aceitar, recusar ou sugerir outra alternativa. O próximo estado depende do que foi executado e das realizações de demanda, geração e disponibilidade.

| Nível | Informação disponível na decisão | Ação da política | Resultado usado para aprender ou avaliar |
|---|---|---|---|
| BESS | SoC, medições locais e de T4, tarifa, previsões causais e limites C quando presentes | P e Q por fase, com MPC econômico e eventual correção residual | Custo, desgaste, respeito aos limites, erro entre potência base e executada, tensão e VUF |
| EVSE | Sessões presentes, energia pendente, prazos informados ou estimados, fases e limites aceitos | Potência de cada sessão até a próxima decisão | Energia faltante na saída, custo, erro de seguimento e recuperação após adiamento |
| PV | Geração disponível, tensão, capacidade do inversor e permissões | Geração e Q por fase onde houver controle | Corte de energia, suporte prestado e saturação |
| Nó | Medidor do transformador, previsões, ofertas locais, compromissos, recusas anteriores e pedido da rede | Seleção de perfis e serviços locais com prazo | Entrega no medidor, custo agregado, qualidade elétrica, obrigações dos usuários e pico posterior |
| Rede | Estado medido ou estimado do alimentador, limites compartilhados, ofertas dos nós e objetivo do operador | Repartição dos pedidos e limites entre nós | Intercâmbio na subestação, custo, perdas, violações, atendimento e distribuição do esforço entre nós |

O superior consegue aprender que adiar a BESS é preferível a adiar um veículo próximo da saída **se a oferta do EVSE expressar a urgência**. Se dois estados indistinguíveis para o nó exigirem decisões diferentes, testar primeiro um novo campo agregado, como energia inadiável até o próximo prazo. Se o dispositivo não puder realizar o serviço, ampliar seu repertório ou revisar o pedido. Aumentar o tempo de treino do coordenador não cria essa capacidade.

### Uma decisão completa

1. Observar o sistema antes da ação. Atualizar ofertas dos dispositivos e formar as ofertas dos nós com uma alocação local conhecida.
2. Descer os pedidos da rede aos nós e dos nós aos dispositivos. Verificar os prazos, os limites e a compatibilidade das ofertas escolhidas. Confirmar de baixo para cima.
3. Executar a primeira ação de cada plano no mesmo passo físico. Todos decidem com a informação disponível antes desse passo. Evitar que um agente veja o resultado físico de outro no mesmo intervalo.
4. Ler os medidores, atualizar SoC e energia pendente e emitir os relatórios. Preservar os compromissos e a recuperação para o passo seguinte.
5. Para RL, registrar observação, pedido proposto, pedido aprovado, resposta dos filhos, execução, recompensa, custos de restrição e próxima observação. Se o verificador interveio, registrar a intervenção. A política deve ser avaliada também pela frequência com que depende dessas correções.

Na primeira versão, manter uma rodada por passo de 15 minutos. Uma oferta recusada deixa de contar como entrega. Aplicar a contingência do [contrato](hierarchical-control.md) e permitir nova negociação no próximo passo. Uma estratégia com duração de uma hora acumula os resultados dos quatro passos, inclusive recusas e intervenções. Se o treino usar desconto por passo, avançar o desconto pelo número de passos transcorridos até a próxima decisão.

## 2. Sequência de treinamento

### A. Dispositivos com parceiros variados

Treinar uma política por vez. Sortear por episódio o comportamento dos demais equipamentos entre regras, perfis históricos e políticas previamente congeladas. Variar horários de chegada, tarifas, geração, erros de previsão, SoC, duração dos pedidos e indisponibilidades. Reservar combinações de parceiros e pedidos para avaliar generalização. Distribuir as condições iniciais sem usar informações futuras do episódio.

Em J1, manter o treinamento autônomo como referência. No [piloto B4](papers/j1-bess.md#b4--piloto-com-restrições-aleatórias), comparar com uma política treinada sob limites C aleatórios, mantendo as observações do residual e o orçamento do CMDP. Selecionar ambas em operação autônoma e avaliá-las congeladas sob as mesmas agendas. Variar recarga e geração como condições externas. Em J3, treinar o nó para comparar ofertas D dos dispositivos congelados e lidar com recusas.

No artigo 2, treinar o agregador com pedidos de redução e recuperação, incluindo saídas antecipadas. O PV pode usar otimização por intervalo. Preservar o PV de fator de potência fixo no caso original. Comparar cada agente com sua referência local antes de liberar suas ofertas para o nível seguinte.

### B. Nó com dispositivos congelados

Congelar pesos, normalização, versões de previsores e parâmetros dos controladores. Os estados físicos continuam evoluindo e o MPC continua replanejando. Inicialmente, usar um conjunto fixo de versões. Depois, sortear uma versão validada por episódio para verificar dependência de um único parceiro.

1. Medir a operação independente sob a mesma tarifa. Identificar quando a soma dos planos individuais cria uma violação ou descumpre o pedido externo.
2. Resolver um MPC nodal sobre as trajetórias oferecidas. Guardar a alocação e o custo de cada solução viável. Esse resultado também pode fornecer demonstrações para inicializar uma política.
3. Treinar o coordenador de RL para escolher uma opção por dispositivo. Excluir opções vencidas ou indisponíveis e verificar a combinação conjunta. Incluir a possibilidade de recusa justificada. Comparar com o MPC sobre o mesmo catálogo.
4. Calcular o retorno com o custo medido no nó e os serviços acordados. Registrar separadamente déficit dos EVs, desgaste, VUF, tensão e sobrecarga. Avaliar o custo da recuperação depois do pedido. Fixar prioridades, tolerâncias e orçamento antes de selecionar checkpoints.

Se o MPC também falha sobre o catálogo, comparar com um despacho conjunto que tenha acesso às decisões individuais. Se este último funciona, investigar a perda de informação ou de alternativas na agregação. Se o MPC sobre o catálogo funciona e a política falha, investigar observações, representação da ação e treino do coordenador.

### C. Rede com nós congelados

Criar um cenário com pelo menos dois nós disputando um limite comum. Treinar ou otimizar a alocação entre eles usando os perfis agregados nos transformadores. Guardar o mapa de fases, as perdas e os recursos de média tensão no modelo de rede. Preservar no nó a responsabilidade de desagregar o pedido.

Comparar nós autônomos, OPF sobre ofertas agregadas e política aprendida. Acrescentar um OPF com acesso aos dispositivos para estimar a perda por agregação. Identificar explicitamente a informação adicional dessa referência. Reavaliar os despachos no mesmo fluxo trifásico e relatar se o modelo de otimização é aproximado.

### D. Quando ajustar mais de um nível

Se a composição congelada perder desempenho, repetir o mesmo episódio com outro parceiro validado e inspecionar as mensagens antes de retreinar. Comparar, nesta ordem, ampliação das ofertas, atualização alternada de um nível por vez e treinamento centralizado com execução descentralizada (CTDE). No CTDE, o crítico pode ver o estado conjunto durante o treino. Cada ator continua limitado ao contrato na execução.

Versionar a política subordinada associada a cada transição. Quando ela mudar, separar ou recolher novamente as experiências usadas pelo superior, pois o mesmo pedido pode passar a produzir outra resposta. Repetir os testes individuais depois de cada ajuste conjunto. Reportar eventual perda de desempenho com outros parceiros.

## 3. Conflitos a reproduzir

| Cenário | Quem pode resolver e com qual informação | Como distinguir solução de deslocamento do problema |
|---|---|---|
| Tarifa baixa sincroniza BESS e EVSE | Nó recebe energia inadiável, prazos e potência adiável. Compara escalonar recargas e adiar a carga da bateria | Medir corrente máxima por fase, duração de sobrecarga, energia faltante e novo pico até a recuperação |
| BESS e EVSE desejam absorver o mesmo excedente PV | Nó compara prazo dos EVs, reserva da BESS, previsão solar e possibilidade de exportação | Medir corte, exportação, custo e energia comprada mais tarde |
| O serviço de balanceamento disputa capacidade do inversor com o despacho econômico | BESS verifica P/Q por fase, energia e perdas. Nó pode reduzir o pedido ativo ou contratar outro recurso | Medir VUF interno, saturação e desvio do P líquido em relação ao MPC |
| Dois nós respeitam seus transformadores e congestionam o alimentador | Rede usa fluxos, ofertas e localização elétrica para redistribuir o esforço | Verificar todas as fases, tensões em outros nós, perdas e recorrência das reduções no mesmo nó |
| Agentes reagem simultaneamente a um preço ou medição | Coordenador compara preço comum, pedidos com duração e atualização escalonada | Medir alternância de sinal, variação de potência, energia adicional movimentada e tempo de estabilização |
| Saída antecipada, oferta vencida ou mensagem perdida | Agente local informa indisponibilidade. Superior retira a capacidade comprometida e replaneja | Separar inviabilidade prévia, mudança externa, erro de previsão e falha do controlador |

**Exemplo para T4.** Com 45 kW residenciais, 80 kW de recarga, 40 kW de carga da BESS e 15 kW de geração, a soma inicial é 150 kW antes das perdas. Se o nó adiar a carga da bateria e reduzir a recarga a 70 kW, a estimativa cai para 100 kW. Em 15 minutos, o plano desloca 10 kWh CA da bateria e 2,5 kWh CA dos veículos. Verificar a recuperação até cada prazo. Comparar os 100 kW com o limite de 125 kVA exige considerar Q, tensão e corrente por fase. O ensaio pressupõe EVSE controlável e é ilustrativo.

Inicialmente, assumir um operador comum. Se os recursos tiverem proprietários distintos, incluir custo de oportunidade, remuneração e possibilidade de recusa. Medir separadamente o ganho do sistema e o resultado de cada participante. Uma solução cooperativa pode ser economicamente incompatível com a participação individual.

## 4. Coordenadores com modelos de linguagem

**Hipótese.** Uma LLM pode adaptar a estratégia a novas combinações de objetivos usando serviços já disponíveis. Para um objetivo numérico fixo, a primeira referência é chamar diretamente o otimizador. O experimento deve identificar quando a interpretação de contexto ou a escolha de ferramentas melhora o resultado.

| Componente | Nó | Rede |
|---|---|---|
| Entrada da LLM | Pedido da rede, compromissos, ofertas agregadas por equipamento e exceções | Pedido do operador, restrições permanentes, ofertas dos nós e eventos |
| Decisão supervisora | Escolher serviços elegíveis, ordem de atendimento e pedidos de alternativas | Traduzir prioridades em objetivos permitidos, selecionar cenários e solicitar nova alocação |
| Ferramentas propostas | `get_device_offers`, `solve_node_mpc`, `evaluate_recovery` | `get_node_offers`, `solve_multiperiod_opf`, `run_power_flow` |
| Saída permitida | Identificador de plano nodal verificado ou recusa motivada | Identificador de alocação verificada ou comunicação de inviabilidade |

### Da instrução ao despacho

Exemplo de instrução do operador às 18h locais de um dia de inverno em Zurique.

> Nas próximas duas horas, reduza o pico de corrente do alimentador. Preserve a energia de saída dos veículos com prazo até as 20h. Entre soluções equivalentes, minimize o desgaste das baterias.

Uma interpretação candidata para o supervisor da rede seria a seguinte. Este objeto é interno ao supervisor. O adaptador emitirá os pedidos do contrato após a validação.

```json
{
  "start": "2023-12-15T17:00:00Z",
  "step_s": 900,
  "steps": 8,
  "objective": "minimize_peak_phase_current",
  "preserve": ["accepted_departure_energy"],
  "deadline_at_or_before": "2023-12-15T19:00:00Z",
  "tie_breaker": "minimize_bess_wear"
}
```

1. Validar o esquema, o horizonte e os objetivos permitidos. Os limites físicos e compromissos ativos permanecem no motor de regras. Se faltar uma decisão essencial, pedir esclarecimento ou manter a estratégia vigente.
2. Obter ofertas que já respeitem os prazos locais. A rede recebe a capacidade agregada e a informação de viabilidade. Os dados individuais das sessões permanecem no agregador.
3. O OPF calcula alternativas por nó. O MPC nodal confirma a desagregação e a recuperação. Cada ferramenta devolve identificador, versão dos dados, custo e restrições ativas.
4. Um verificador independente confere o plano contra o estado atualizado, as respostas locais e o fluxo de potência. Apenas o executor pode emitir pedidos referentes a planos aprovados. Uma verificação com previsões não garante o resultado físico futuro.
5. Em caso de plano vencido, resposta inválida, ausência de solução ou estouro do prazo de cálculo, usar o coordenador numérico de referência se houver tempo e dados. Caso contrário, aplicar a contingência local do contrato. Registrar a falha e medir a entrega real.

Manter o controle numérico a cada 15 minutos. Comparar chamadas da LLM a cada passo, a cada hora e por evento, como mudança de objetivo, recusa ou perda de disponibilidade. Com quatro nós e uma rede, uma chamada por coordenador em cada um dos 35.136 passos de 2024 resultaria em 175.680 chamadas, antes de repetições. Contabilizar também o custo e o atraso de cada ferramenta.

### Como desenvolver e avaliar a LLM

1. Começar com um modelo pré-treinado, instruções fixas e ferramentas tipadas. Executar primeiro em paralelo ao coordenador de referência, apenas registrando propostas.
2. Criar demonstrações com pedidos, estado permitido, ferramentas chamadas, planos verificados e resultados. Usar apenas os cenários de treino. Comparar exemplos no contexto com a configuração inicial.
3. Considerar ajuste supervisionado se persistirem erros sistemáticos de interpretação ou escolha de ferramentas. Reservar famílias inteiras de pedidos e combinações de prioridades para validação.
4. Investigar RL com retorno do simulador somente se justificar o custo adicional. Penalizar falsos relatos de sucesso e medir a dependência do verificador. A avaliação final deve recalcular a entrega com dados físicos independentes da resposta textual.

## 5. Experimento que separa os efeitos

| Variante | Nó | Rede | Pergunta |
|---|---|---|---|
| A | Dispositivos autônomos | Sem coordenação | Quanto conflito ocorre espontaneamente? |
| B | MPC | OPF | Quanto a coordenação numérica já resolve? |
| C | RL com dispositivos congelados | RL com nós congelados | O aprendizado reproduz ou melhora a alocação sob informação limitada? |
| D | LLM + MPC | OPF | A supervisão local acrescenta valor? |
| E | MPC | LLM + OPF | A interpretação da solicitação global acrescenta valor? |
| F | LLM + MPC | LLM + OPF | As duas supervisões se complementam ou propagam erros? |
| G | Despacho conjunto dos dispositivos | OPF centralizado | Qual é o efeito de ampliar a informação e remover a agregação? |

**Separar duas provas.** Na primeira, entregar a todas as variantes o mesmo objetivo estruturado e comparar a coordenação. Na segunda, fornecer a mesma instrução em linguagem natural à LLM e a um interpretador determinístico. Usar a tradução humana de referência com o mesmo otimizador para isolar o custo de interpretar errado. Incluir paráfrases, ambiguidades, pedidos impossíveis, metas inéditas dentro do catálogo e serviços indisponíveis.

Fixar cenários, previsões, estados iniciais, parceiros, tolerâncias, tempo e orçamento de ferramentas nas comparações pareadas. Registrar a versão da LLM, instruções, parâmetros de amostragem, chamadas e resultados. Repetir execuções para medir variabilidade. Seguir o [protocolo temporal e de sementes](hierarchical-validation.md#3-protocolo-comum-de-avaliação).

Publicar custo e serviço entregue, violações, recusas, viabilidade antes e depois do verificador, frequência de contingência, latência mediana e p95, decisões fora do prazo e custo por decisão. Contabilizar os passos em que a referência assumiu o controle. Se uma LLM só melhorar a interpretação, manter seu papel na interface com o operador e avaliar a execução numérica separadamente.

## 6. Fundamentação e limites

| Literatura | Uso nesta proposta |
|---|---|
| [Bailey et al. (2025), Electric Vehicles and the Energy Transition](https://doi.org/10.1257/aeri.20240476) | O experimento de campo encontrou novos picos de recarga sincronizada sob tarifas horárias e benefícios da recarga gerenciada. Motiva o ensaio BESS–EVSE. A dimensão do efeito em T4 precisa ser medida. |
| [Papoudakis et al. (2019), revisão de não estacionariedade](https://arxiv.org/abs/1906.04737) e [Lowe et al. (2017), Multi-Agent Actor-Critic](https://arxiv.org/abs/1706.02275) | Fundamentam o problema de parceiros que mudam durante o treino, o uso de críticos com informação conjunta e a exposição a diferentes políticas. |
| [Nachum et al. (2018), Data-Efficient Hierarchical Reinforcement Learning](https://arxiv.org/abs/1805.08296) e [Nekoei et al. (2023), Multi-Timescale Learning](https://arxiv.org/abs/2302.02792) | Motivam controlar a versão das políticas inferiores e comparar atualizações sequenciais e em escalas diferentes. O congelamento por nível é uma escolha experimental deste projeto. |
| [Zhang et al. (2025), Grid-Agent](https://arxiv.org/abs/2508.05702) | Precedente para planejamento por LLM, ferramentas de fluxo e validação em redes de teste. A entrega contínua de serviços por agentes congelados permanece uma hipótese. |
| [Zhang et al. (2026), LLM-Guided Safe Reinforcement Learning](https://arxiv.org/abs/2603.14018) | Investiga LLM e RL na reconfiguração de topologia. O espaço de decisões difere da repartição de flexibilidade de BESS e EVSE. |
| [Shamseldein (2026), Grid-Mind](https://arxiv.org/abs/2602.20683) | Precedente para converter pedidos em linguagem natural em estudos de conexão com ferramentas de simulação. O desempenho em estudos de conexão não determina a latência em controle contínuo. |
| [Mylonas et al. (2026), PowerAgentBench-SS](https://arxiv.org/abs/2606.18789) | Inspira avaliação independente, orçamento de ferramentas e registro de evidências. Aqui acrescentamos a evolução temporal do SoC, os prazos de recarga e a recuperação. |

Os links do arXiv identificam as versões abertas consultadas. Esta seleção é direcionada e complementa a [literatura sobre composição, ofertas e recursos](hierarchical-validation.md#1-o-que-a-literatura-sustenta). Nenhum desses resultados estabelece que uma LLM supera MPC ou OPF na arquitetura proposta.
