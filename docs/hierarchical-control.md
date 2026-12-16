# Contrato entre rede, nó e dispositivos

Contrato experimental v0.1 · 16/12/2026 · [Literatura e plano de experimentos](hierarchical-validation.md) · [Treinamento, conflitos e LLMs](hierarchical-training.md)

**Decisão de arquitetura — C + D.** Cada dispositivo opera autonomamente mesmo que nunca receba uma mensagem. A mesma regra vale para o nó diante da rede.

- **C · Limites operacionais.** O superior informa a faixa admissível na conexão e sua validade. Dentro dela, o agente escolhe sua atuação. Um teto de carga de +10 kW permite ficar ocioso e descarregar. O limite válido é obrigatório enquanto vigente.
- **D · Negociação de serviços.** O superior consulta alternativas e pode selecionar uma oferta. O agente pode recusar ou fazer contraproposta. Só há compromisso após seleção explícita e confirmação de viabilidade. Pedir −20 kW durante uma hora exige avaliar energia, potência, custo e recuperação.

[J1](papers/j1-bess.md) valida a operação autônoma e um subconjunto de C em ensaio separado. [J3](papers/j3-node.md) introduz D entre nó e dispositivos. [J4](papers/j4-network.md) aplica C e D entre rede e nós. As mensagens a seguir são uma especificação proposta para esses trabalhos.

## 1. Quem decide o quê

| Agente | Observa ou mantém localmente | Recebe do superior | Decide | Devolve ao superior |
|---|---|---|---|---|
| Rede | Topologia, impedâncias, limites por fase, medidas disponíveis na subestação e nos alimentadores, estimativas de estado e incerteza | Do operador externo, quando houver, objetivo de intercâmbio, tarifa, restrições e horizonte | Como repartir o esforço entre os nós sem violar restrições compartilhadas | Intercâmbio medido, capacidade residual, custo, violações e solicitações não atendidas |
| Nó | Medidor do transformador, tensões da barra, carga não controlável prevista, limites locais, ofertas e compromissos dos dispositivos | Referência ou faixa de intercâmbio no medidor, preço opcional, prazo e tolerância | Como repartir o serviço entre BESS, EVSE e PV, considerando fases, perdas e prazos | Oferta agregada no medidor, compromissos, P/Q medidos por fase, desvios e restrições ativas |
| BESS | SoC, limites de energia e potência, eficiência, perdas, P/Q executados, tensão local, medidor e previsões causais permitidas | C opcional de P total em J1. Pedidos D em J3 | Trajetória de energia e comando P/Q por fase | Estado, faixa instantânea, base, P/Q executados e saturação. Em J3, perfis viáveis e custo incremental |
| Agregador EVSE | Sessões conectadas, fases, limites dos carregadores, energia pendente e prazos conhecidos ou estimados | Perfil agregado de carga, limites por fase, incentivo ou pedido de adiamento | Quais veículos carregar, quando e a que potência | Perfis agregados viáveis, energia inadiável por prazo, recuperação posterior, risco de déficit e consumo entregue |
| PV | Geração disponível estimada, conexão por fase, tensão, capacidade do inversor e permissões de controle | Limite de exportação, pedido de Q ou redução de geração, duração | P/Q por inversor dentro das permissões | Disponibilidade prevista, pares P/Q viáveis, geração efetiva, corte em kWh e causa de limitação |

O nó também recebe as respostas dos dispositivos. A rede recebe as respostas dos nós. O nível superior não precisa de identificadores de veículos, trajetórias individuais, pesos das redes neurais ou detalhes dos inversores. O SoC pode ser registrado no experimento sem ser transmitido à rede. Reduzir dados compartilhados não constitui garantia formal de privacidade.

### Fronteiras de medição

- **Dispositivo.** Medir nos terminais CA. Para um agregador EVSE, somar os carregadores associados por fase. Reservas da bateria referem-se à energia nas células.
- **Nó.** Medir no terminal de baixa tensão do transformador, conforme `GridView.meter` e `GridView.columns`. T4 engloba `bus_004_lv` e os quatro pontos de seus alimentadores. O medidor já inclui as ações dos dispositivos. Não as somar de novo.
- **Rede.** Medir no ponto de conexão da subestação. Modelar separadamente transformadores, linhas e recursos da média tensão. A soma dos medidores de baixa tensão não representa sozinha o intercâmbio da subestação.

Cada conexão tem um cadastro estático com `connection_id`, agente superior, terminal, fases conectadas, mapeamento de fases para o nível superior, bases de tensão, limites nominais, serviços suportados e modo local de contingência. A rede precisa conhecer a correspondência elétrica entre terminais antes de combinar vetores por fase.

## 2. Sequência de uma decisão

| Momento | Mensagem | Conteúdo e efeito |
|---|---|---|
| Cadastro ou mudança física | `capability` ↑ | Serviços, fases, limites nominais, possibilidade de V2G, corte de PV ou controle de Q, versão do cadastro |
| C · Antes de agir | `limits` ↓ | Faixa, conexão, início e duração. Registrar aplicação ou incompatibilidade. Independe de oferta e de contratação |
| D · Antes de agir | `offer` ↑ | Medição datada, perfil de referência e alternativas viáveis, custo e incerteza. A oferta tem validade curta e desconta recursos já comprometidos |
| D · Antes de agir | `request` ↓ | Consultar um alvo ou selecionar uma alternativa identificada, indicando ponto de medição, intervalo e tolerâncias |
| D · Antes de agir | `response` ↑ | Responder à consulta com oferta ou recusa. Para uma seleção, confirmar, recusar ou propor alternativa. Uma contraproposta exige nova seleção |
| Depois de agir | `report` ↑ | Solicitação, compromisso, comando e resultado executado, desvios, energia, restrições ativas e validade das medições |

Aplicar C antes de calcular as alternativas. Na ausência de D, seguir a política local com os limites vigentes. Para D, recolher ofertas de baixo para cima. Em seguida, a rede solicita aos nós e os nós solicitam aos dispositivos. Um nó confirma à rede depois de verificar a combinação das respostas locais. Na simulação inicial, usar uma rodada por passo, sem aguardar uma negociação indefinida. Uma contraproposta pode originar uma nova solicitação no próximo passo.

O agente aplica somente a primeira ação do plano local. A cada passo, atualiza os estados e preserva os compromissos ainda válidos. O plano previsto para amanhã só se torna obrigação após confirmação explícita para esse prazo. Registrar separadamente horizonte previsto, duração comprometida e validade da oferta.

## 3. Convenções comuns

| Campo ou grandeza | Convenção proposta |
|---|---|
| Identidade | `version`, `id`, `sender`, `receiver`, `connection_id`, `issued_at`. Referenciar `limits_ids` ativos em C e `request_id` em D. Uma solicitação baseada numa oferta inclui `offer_id` e `option_id` |
| Tempo | UTC em ISO 8601. Intervalos [início, fim), `step_s=900` no 5bus_v3. Datas locais Europe/Zurich apenas para calendário e tarifa. `measured_at` identifica a amostra e `available_at` quando passou a ser conhecida |
| Vetores | Ordem explícita em `phases`. Perfil de dimensão [passo, fase]. Campo ausente significa não solicitado ou indisponível conforme o cadastro. Zero é um valor físico. Não transformar fase ausente em dado medido |
| Potência ativa | `p_kw` positivo para consumo/importação, negativo para geração/descarga. `p_total_kw` é a soma algébrica das fases |
| Potência reativa | `q_inj_kvar` positivo para injeção capacitiva na rede. Converter o Q de importação do medidor com sinal oposto. Não inverter novamente o Q do comando da BESS |
| Energia e preço | kWh, CHF e CHF/kWh no caso suíço. `soc_frac` entre 0 e 1. Identificar energia CA, energia nas células e perdas. Converter para pu na fronteira do ambiente |
| Qualidade | Tensão em pu, VUF em %, corrente em A e carregamento como fração da corrente nominal. Indicar escopo, fases e janela para qualquer métrica agregada |
| Proveniência | Marcar valores como medidos, estimados ou previstos. Incluir instante de emissão da previsão. Na decisão t só entram dados disponíveis até t |

Usar dicionários nomeados no protótipo. O protocolo de transporte fica fora do primeiro artigo.

## 4. Como representar a flexibilidade

Em J1, divulgar a faixa instantânea e o estado local para diagnóstico. Em D, calcular o custo de oportunidade como `J(alternativa) − J(autônomo)` sob os mesmos limites C, SoC inicial, previsões e horizonte. Incluir energia, perdas contabilizadas uma vez, desgaste, recuperação e o mesmo critério de ajuste terminal. Informar separadamente o impacto estimado na qualidade de tensão.

Começar com poucas **trajetórias alternativas completas**, incluindo a operação local de referência. Cada alternativa contém `option_id`, `p_kw`, `q_inj_kvar`, duração, custo incremental em relação à referência, condições de validade e, se necessário, recuperação ou reserva final. Marcar se foi verificada no modelo para uma previsão específica ou em um conjunto de cenários. Informar probabilidade somente quando houver calibração.

Um perfil é uma escolha indivisível. Não combinar o maior P de uma opção com o maior Q de outra, nem selecionar o melhor passo de cada trajetória. Por exemplo, uma bateria com 10 kWh disponíveis nas células e eficiência de descarga de 0,95 pode entregar no máximo 9,5 kWh CA antes de outras perdas. Oferecer 20 kW durante 15 minutos não implica conseguir sustentá-los por uma hora.

**BESS.** Verificar potência aparente por fase, carga e descarga agregadas, SoC compartilhado, perdas de transferência e de Q, reserva e desgaste. Um pedido de potência total deixa liberdade para redistribuir P por fase. Uma referência por fase consome parte dessa liberdade.

**EVSE.** Uma redução de 10 kW por 15 minutos desloca 2,5 kWh CA. Anunciar quando será possível recuperá-los, respeitando prazos, potência e eficiência. Distinguir prazo declarado de estimativa. Não oferecer descarga sem V2G. Uma obrigação de saída que já era inviável precisa ser registrada separadamente do déficit causado pelo pedido.

**PV.** Com P positivo para importação, geração disponível de 12 kW e exportação limitada a 8 kW implicam `p_kw >= -8` no terminal em questão. Recalcular a disponibilidade de Q em função de P e da capacidade aparente. Com fator de potência fixo e corte desabilitado, o PV contribui para a previsão e não oferta esses controles.

**Nó.** Construir cada alternativa com uma combinação concreta de perfis locais e uma previsão das cargas restantes. Verificar tensão, VUF e corrente por fase com o modelo ou estimador permitido. Guardar a alocação interna para executá-la e publicar apenas o perfil resultante no medidor. Uma soma de máximos individuais pode ser inviável. A rede aplica o mesmo princípio entre nós e testa as restrições compartilhadas.

O custo incremental deve informar quais parcelas inclui. Na comparação global, liquidar a energia uma única vez na fronteira escolhida, somar desgaste e custos de serviço pertinentes e separar transferências financeiras internas. Não somar contas de dispositivo, nó e rede sobre a mesma energia.

## 5. Serviços e prioridade

Os objetivos locais orientam a decisão autônoma. A tabela descreve também serviços candidatos a D, sujeitos à validação de cada recurso.

| Serviço | Parâmetros do pedido | Como verificar |
|---|---|---|
| Economia local | Tarifa conhecida e reserva opcional | Custo real, desgaste e ajuste terminal ao fim da avaliação |
| `phase_balance` | Intervalo, escopo do VUF e critério de tensão | Excesso de VUF em %.h, excesso de tensão em pu.h, custo incremental e potência líquida desviada do MPC |
| `track` | Referência absoluta P e/ou Q, total ou por fase, tolerância e prazo | Erro do executado contra o compromisso no mesmo medidor |
| C · `limits` | Limites inferiores e superiores de P e/ou Q, por fase ou totais | Magnitude e duração fora do envelope |
| `reserve` | Energia mínima nas células ou energia de recarga até um instante | Déficit de energia no prazo e custo de recuperação |

Começar com um serviço principal por pedido. Preço é incentivo, referência é alvo com tolerância e envelope é limite. Um preço baixo, sozinho, não garante redução de pico. Um orçamento médio do CMDP não garante tensão admissível a cada passo. Distinguir o limite instantâneo, a métrica acumulada e a expectativa de treinamento. Não transmitir o multiplicador de treinamento como se fosse uma diretiva operacional.

Em J1, o MPC calcula a base e a política residual atua por fase em cada passo. O orçamento do CMDP permanece fixo para a política treinada. Um limite C restringe a ação admissível. A validação de outro orçamento de tensão exigiria um estudo próprio.

### Conflitos e comunicação

1. Preservar os limites físicos. Aplicar C e verificar os compromissos vigentes antes de negociar. Se um novo limite tornar uma entrega inviável, respeitar a faixa fisicamente possível, comunicar o desvio e renegociar. Se a interseção for vazia, registrar a falha e preservar a segurança física.
2. Entre opções viáveis, cumprir o serviço aceito e usar o custo como desempate. Nunca comprometer a mesma flexibilidade duas vezes.
3. Processar o mesmo identificador uma única vez. Rejeitar pedido vencido, desconhecido ou baseado em oferta substituída. Para alterar um compromisso ativo, referenciar explicitamente o pedido substituído e confirmar a mudança.
4. Sem comunicação, conservar limites e compromissos ainda válidos enquanto viáveis. Retirar cada obrigação no vencimento, preservando o estado e os limites permanentes. A ausência de mensagens não desativa a correção residual.
5. Se o estado mudar depois do aceite, reportar a entrega parcial ou falha com motivo, por exemplo `soc_min`, `phase_rating`, `ev_departure`, `pv_unavailable` ou `stale_data`. Recalcular a oferta. Não redefinir o alvo retroativamente.

## 6. Exemplo de uma decisão em T4

Exemplo numérico ilustrativo de um futuro ensaio com EVSE controlável. Previsão de importação de 100 kW no medidor, BESS inicialmente ociosa e pedido da rede para importar 70 kW durante 15 minutos. O nó propõe descarga de 20 kW e adiamento de 10 kW de recarga. Verificar o fluxo por fase e a recuperação dos EVs antes de aceitar. A diferença de 30 kW é uma estimativa inicial, pois as perdas e a carga podem variar.

Exemplo de D em J3. Após avaliar a oferta `b1-42`, T4 seleciona a alternativa `discharge-20` por um passo. A reserva depende da confirmação da BESS.

```json
{
  "version": "0.1",
  "id": "r17",
  "sender": "T4",
  "receiver": "b1",
  "connection_id": "b1_ac",
  "issued_at": "2023-06-15T16:00:00Z",
  "start": "2023-06-15T16:00:00Z",
  "step_s": 900,
  "steps": 1,
  "offer_id": "b1-42",
  "option_id": "discharge-20",
  "service": "track",
  "p_total_kw": [-20.0],
  "tolerance_kw": 0.5
}
```

| Registro | Resultado ilustrativo |
|---|---|
| Resposta de b1 | `request_id=r17`, `accepted`, compromisso de −20 kW |
| Comando da BESS | P = [−7, −7, −6] kW, Q = [0, 0, 0] kvar |
| Execução nos terminais | P = [−7, −7, −6] kW. Energia CA entregue de 5 kWh. Sem perdas adicionais, as células cedem 5/0,95 kWh |
| EVSE | Consumo de referência de 25 kW, compromisso e execução de 15 kW. Recuperar 2,5 kWh CA no prazo |
| Relatório do nó | Importação medida de 72 kW. Erro de +2 kW em relação ao compromisso de 70 kW. Verificar a tolerância da rede independentemente do aceite da BESS |

O exemplo distingue seguir um comando do dispositivo e prestar um serviço no transformador. Sem uma referência contrafactual medida, a redução efetiva em relação ao que teria acontecido sem controle é uma estimativa. O erro contra o alvo absoluto é observável.

## 7. Ponto de partida no repositório

- [BaseController](../controllers/base.py) recebe observação e objetivo. O [plano de J1](papers/j1-bess.md) propõe limites opcionais no MPC e verificação da ação final sem alterar as entradas do SAC.
- [Observação local](../controllers/sac/observation.py) e [coletor Torch](../controllers/sac/torch_collection.py) permitem medições do equipamento e do medidor de T4. Tensões internas das residências entram na avaliação do simulador. Não expor essas medições ao ator no ensaio local.
- [ResidualCollector](../controllers/residual_sac/collector.py) acrescenta a potência do MPC. Registrar pedido do superior, base do MPC, comando corrigido e ação executada em campos distintos.
- [CMDP](../controllers/residual_sac/cmdp.py) usa um orçamento fixo no treinamento. [MicrogridEnv](../torch_environment/powerflow_torch_environment/microgrid_env.py) aceita preços locais, mas isso não garante sua propagação ao MPC e ao ator. [Rewards](../torch_environment/powerflow_torch_environment/rewards.py) já contém termos de seguimento e limites. Conferir escopo e atualização temporal antes de usá-los como contrato dinâmico.
- [Caso 5bus_v3](../data/switzerland/5bus_v3/devices.json) é o cenário inicial. [compare_grid](../tools/compare_grid.py) fornece a referência para avaliar o medidor e a rede interna. Consultar o [plano de validação](hierarchical-validation.md) antes de ampliar o cenário.
