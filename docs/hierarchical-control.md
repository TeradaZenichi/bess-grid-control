# Contrato entre rede, nó e dispositivos

Contrato experimental v0.3 · 17/12/2026 · [Literatura e plano de experimentos](hierarchical-validation.md) · [Treinamento, conflitos e LLMs](hierarchical-training.md) · [Interesses e cooperação](stakeholders.md) · [Privacidade e GEE](privacy-emissions.md)

**Decisão de arquitetura — C + D.** Cada dispositivo opera autonomamente mesmo que nunca receba uma mensagem. A mesma regra vale para o nó diante da rede.

- **C · Limites operacionais.** O superior informa a faixa admissível na conexão e sua validade. Dentro dela, o agente escolhe sua atuação. Um teto de carga de +10 kW permite ficar ocioso e descarregar. O limite válido é obrigatório enquanto vigente.
- **D · Negociação de serviços.** O superior consulta alternativas e pode selecionar uma oferta. O agente pode recusar ou fazer contraproposta. Só há compromisso após seleção explícita e confirmação de viabilidade. Pedir −20 kW durante uma hora exige avaliar energia, potência, custo e recuperação.

[J1](papers/j1-bess.md) valida a operação autônoma e um subconjunto de C em ensaio separado. [J3](papers/j3-node.md) introduz D entre nó e dispositivos. [J4](papers/j4-network.md) aplica C e D entre rede e nós. As mensagens a seguir são uma especificação proposta para esses trabalhos.

## 1. Quem decide o quê

Ver a [notação comum aos cinco artigos](notation.md) para índices, sinais e unidades.

![Mensagens recebidas e enviadas por rede, nó, bateria, inversor fotovoltaico e agregador de recarga](papers/contracts.svg)

Cada linha representa uma conexão. Por exemplo, o nó recebe a faixa da rede na segunda linha e define limites próprios para cada recurso nas três seguintes. Em D, qualquer controlador pode aceitar, recusar ou propor uma alternativa. A figura resume o contrato planejado. Em J1, apenas a faixa temporária de potência ativa total chega ao BESS.

Na [arquitetura dos cinco trabalhos](papers/README.md), o operador externo é uma fonte opcional de solicitações. Em J4, um roteiro pode simular o operador do sistema a montante. Sem solicitação externa, a rede ainda precisa resolver congestionamentos compartilhados. Em J3, o roteiro representa diretamente a rede perante o nó.

**O que chega à rede.** Informar ponto de medição, intervalo, grandeza, unidade e natureza da solicitação. Um teto obrigatório de importação de 2 MW na subestação das 18h às 21h é um limite C. Já um pedido D de redução de 300 kW requer perfil de referência, tolerância e eventual remuneração. A rede responde com a parcela viável e depois informa a entrega medida.

**Exemplo de negociação.** Para reduzir a importação em 300 kW das 18h às 18h15, a rede consulta as ofertas e testa uma divisão inicial de 100 kW em T1, 150 kW em T2 e 50 kW em T4. Em T4, o nó consulta a bateria sobre descarregar 30 kW a partir do repouso e o agregador sobre adiar 20 kW de recarga. O agregador verifica se consegue recuperar os 5 kWh antes das partidas. Se recusar, o nó pode oferecer uma redução menor e a rede reavalia a divisão.

Cada dispositivo escolhe sua atuação. O nó confere o efeito no transformador e a rede verifica os fluxos e a entrega na subestação. As somas acima são estimativas iniciais. Perdas e variações de carga podem exigir ajustes antes da confirmação.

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

### Participação e pagamento em D

Para o BESS, a [especificação de implementação](bess-contract-implementation.md) detalha a conversão de pedidos em restrições do MPC, a verificação no Torch e a liquidação.

O [plano do operador do BESS](bess-operator.md) detalha a implementação, os testes de aceite e as referências para a primeira conexão entre prestador e comprador.

Extensão proposta para J3 e J4. O comprador é o nível que solicita o serviço e o prestador é quem confirma a entrega. O nó pode exercer os dois papéis em conexões diferentes. O diagrama mostra o custo de oportunidade no caso cooperativo. Com proprietários distintos, divulgar o preço pedido e manter o custo privado no registro experimental.

| Mensagem | Campos econômicos propostos | Efeito |
|---|---|---|
| `offer` ↑ | `option_id`, `ask_chf`, `valid_until` | Valor pedido pelo perfil completo, incluindo recuperação. Com operador comum, compartilhar `opportunity_cost_chf` para alocação |
| `request` ↓ | `request_id`, `offer_id`, `option_id`, `payment_chf`, `settlement_rule` | Na seleção, propor valor total e regra de liquidação. Zero indica serviço gratuito. Uma consulta sem preço não firma compromisso |
| `response` ↑ | `request_id`, `status`, `reason` | `accepted` confirma os termos selecionados. `rejected` encerra o pedido. `counteroffer` referencia nova oferta que exige seleção |
| `report` ↑ | `request_id`, perfil entregue, desvios e recuperação | Prestador informa a execução. Comprador confere a entrega na fronteira acordada |
| `settlement` ↓ | `request_id`, `settled_chf`, `reason` | Após a verificação, comprador comunica o valor reconhecido. Registrar a mesma transferência uma vez em cada lado, com sinais opostos |

No ensaio inicial, pagar o valor fixo integral se o perfil cumprir as tolerâncias pactuadas em todos os passos e zero em caso contrário. Registrar separadamente falhas de medição como pendências. Se um novo limite C tornar a entrega inviável, priorizar segurança, avisar o comprador, registrar a causa e aplicar a regra acordada. Não oferecer a mesma capacidade duas vezes.

Em S2 aplicar apenas C e registrar execução. Em S3 comparar D gratuito com D remunerado. Não exigir estes campos de J1. O [protocolo dos três cenários](stakeholders.md) define a comparação com S1.

### Perfis de acesso e exceções ao fluxo de ofertas

Registrar `information_profile` por conexão no cadastro. Aplicar a seleção de campos antes de montar observações, mensagens e históricos. O [perfil de informação](privacy-emissions.md) restringe o fluxo descrito acima, inclusive os dados visíveis no diagrama. Limites C, identificação, validade, compromisso e medição de entrega permanecem disponíveis. Separar registros de diagnóstico de J1 das mensagens enviadas ao nó.

| Perfil | Ajuste em D |
|---|---|
| I1 | Permitir acesso privilegiado aos estados e modelos apenas no ensaio de referência |
| I2 | Usar o catálogo agregado na conexão. Em S3 enviar preço pedido, sem revelar o custo privado |
| I3 | Substituir o catálogo por faixa e preço do passo. Solicitar um alvo absoluto e revalidar localmente prazos e recuperação |
| I4 | Omitir `offer`, `offer_id` e `option_id`. Enviar alvo absoluto, janela, tolerâncias e termos de pagamento. Responder apenas com aceite ou recusa, sem causa privada. Reportar entrega e liquidar por `request_id` |

Em I3 e I4, identificar pedidos diretos por `request_id`. Uma resposta positiva confirma apenas o alvo e a janela explicitados. Bloquear campos privados também em mensagens de erro. Um agente com acesso I1 em simulação não pode repassar esses dados a outra conexão sob I2–I4.

### Informação ambiental opcional em J3 e J4

| Origem → destino | Campos propostos | Uso |
|---|---|---|
| Fonte de dados → nó ou rede | `carbon_forecast_kgco2e_per_kwh`, `issued_at`, `available_at`, `start`, `step_s`, `steps`, `source` | Previsão causal alinhada ao horizonte. Série realizada separada para avaliação |
| Configuração do nó → J3 | `carbon_price_chf_per_kgco2e` | Peso do objetivo local. Não gera pagamento ao dispositivo |
| Operador externo → rede, opcionalmente rede → nó | `carbon_budget_kgco2e`, `connection_id`, `start`, `step_s`, `steps` | Meta acumulada na fronteira indicada, distinta de um limite instantâneo C |
| Coordenador → emissor da meta | `emissions_kgco2e`, `budget_excess_kgco2e`, `connection_id`, janela e fonte | Resultado agregado após a janela. Se o perfil restringir o relatório, calcular na avaliação com a medição autorizada |

Esses campos ficam fora das interfaces de BESS, PV e EVSE. O nó traduz sua decisão em C para restrições operacionais e D para serviços voluntários. Uma meta ambiental não autoriza impor em C um serviço recusado em D.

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

Em J1, divulgar a faixa instantânea e o estado local para diagnóstico. Em D, calcular o [custo de oportunidade](stakeholders.md#2-custo-de-oportunidade-e-aceite) antes da receita do novo pedido, sob os mesmos limites C, estado inicial, previsões e horizonte. Incluir energia, perdas contabilizadas uma vez, desgaste, recuperação e o mesmo critério de ajuste terminal. Informar separadamente o impacto estimado na qualidade de tensão.

Começar com poucas **trajetórias alternativas completas**, incluindo a operação local de referência. Cada alternativa contém `option_id`, `p_kw`, `q_inj_kvar`, duração, custo incremental em S1 ou preço pedido em S3, condições de validade e, se necessário, recuperação ou reserva final. Marcar se foi verificada no modelo para uma previsão específica ou em um conjunto de cenários. Informar probabilidade somente quando houver calibração.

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
