# J4 · Coordenação da rede de distribuição

Artigo de revista · Projeto futuro · [Índice de publicações](README.md) · [Oferta do nó](j3-node.md)

**Título provisório** — *Scalable Hierarchical Coordination of Active Distribution Networks Using Aggregated Flexibility*

**Pergunta.** Quanto desempenho se perde ao substituir decisões individuais por ofertas agregadas de nós e quanto se economiza em informação, comunicação e tempo de cálculo?

**Interesse da distribuidora.** Resolver restrições comuns aos nós e verificar o intercâmbio na subestação. Em R-A, comparar operação sem pedido externo com o [exemplo de redução de importação](../hierarchical-control.md#1-quem-decide-o-quê). Registrar quais nós foram acionados repetidamente, o custo incremental de cada um e a parcela do pedido que ficou sem atendimento. Os nós preservam a escolha dos dispositivos.

## Contribuições propostas

Em R-A, repetir os [três cenários de cooperação](../stakeholders.md) entre rede e nós. Fixar a política interna dos nós e variar a participação entre níveis. Conferir os pagamentos por conexão e separar o saldo da distribuidora do custo coletivo.

1. Quantificar a perda de flexibilidade causada pela representação agregada e pela decisão do coordenador em redes trifásicas desequilibradas.
2. Avaliar o custo de escalar o número de nós, a diversidade das ofertas e o horizonte temporal sob restrições compartilhadas.
3. Determinar quando a coordenação numérica basta e quando uma supervisão que interpreta solicitações variáveis justifica seu custo operacional.

## Cenário e métodos

Começar com dois ou mais nós controláveis ligados por um alimentador que possa congestionar mesmo quando cada transformador respeita seu próprio limite. Repetir em rede maior com impedâncias, consumos e penetrações PV distintas. Documentar extensões de baixa tensão, perdas, correspondência de fases, geração de média tensão e limites da subestação.

Aplicar C no medidor de cada nó e D para negociar trajetórias agregadas. Comparar limites isolados com limites e negociação sob os mesmos cenários. Cada nó mantém autonomia para repartir o esforço entre os dispositivos.

Congelar as versões dos nós e dos dispositivos no estudo principal. A rede recebe ofertas, compromissos, medições e previsões permitidas. O OPF multiperíodo escolhe perfis por nó. O verificador avalia as decisões em fluxo trifásico e cada nó executa a alocação local. A rede mede o resultado na subestação e em cada restrição compartilhada.

| Referência | Informação e decisão | Uso na análise |
|---|---|---|
| R0 · Nós autônomos | Objetivos locais sem alocação comum | Medir o conflito original |
| R1 · Despacho centralizado | Acesso às variáveis dos dispositivos, mesmas previsões causais | Referência de maior informação. Registrar aproximações, tolerâncias e eventual lacuna de otimalidade |
| R2 · OPF sobre ofertas | Somente alternativas agregadas verificadas pelos nós | Comparar com R1 para estimar a perda associada à representação |
| R3 · Coordenador aprendido | Mesmas ofertas, sensores, horizonte e verificador de R2 | Comparar com R2 para avaliar a política de decisão |
| R4 · LLM + OPF | Mesmas ferramentas de R2 com supervisor para definir objetivos e cenários | Separar tradução de pedidos, planejamento e custo computacional |

Ao interpretar R2−R1, igualar modelos, previsões e critérios tanto quanto possível. Se a informação, a aproximação física ou o solucionador também mudarem, reportar a diferença conjunta. Comparar custos entre soluções de viabilidade equivalente. Manter a previsão perfeita em uma referência separada.

## Experimentos e figuras

| Ensaio | Variação | Evidência |
|---|---|---|
| R-A · Conflito espacial | Importação simultânea, fluxo reverso solar, tensão de fim de linha e congestionamento de uma fase | Mapas de tensão e carregamento, perdas, intercâmbio e esforço por nó |
| R-B · Compressão das ofertas | Potência total, perfil por fase e catálogo de trajetórias. Variar número de opções, horizonte e validade | Fronteira entre bytes por decisão, custo, serviços recusados e erro de entrega |
| R-C · Escala | Aumentar número de nós e dispositivos por nó separadamente. Repetir sob o mesmo orçamento de cálculo | Tempo de solução e de ponta a ponta, p95, memória, mensagens e decisões atrasadas |
| R-D · Falhas | Atrasos, ofertas vencidas, nó indisponível e erro de previsão correlacionado | Violações durante contingência, duração da recuperação e parcela de pedidos não atendidos |
| R-E · Adaptação opcional | Comparar pedido estruturado, interpretação determinística e LLM. Fixar o coordenador nodal e variar apenas a supervisão da rede | Erro de interpretação, inviabilidade antes e depois do verificador e ganho líquido frente ao OPF direto |
| R-F · Privacidade | Variar I1–I4 entre rede e nós, mantendo a interface local fixa | Capacidade de inferir estados internos, tráfego, custo e entrega na subestação |
| R-G · GEE | Comparar operação econômica, preços de carbono locais e orçamento global | Emissões na subestação, excesso de orçamento, perdas e custo por kg CO₂e reduzido |

Aplicar o [protocolo de privacidade e GEE](../privacy-emissions.md). Em R-B muda a representação da oferta. Em R-F muda o acesso aos dados do prestador.

Acompanhar a distribuição de reduções de serviço por nó e a energia adiada até a recuperação. Liquidar o custo no ponto de conexão da rede. Separar desgaste e pagamentos internos. Verificar no OpenDSS os casos críticos e uma amostra representativa de operação normal.

**Critério de conclusão.** Identificar quais representações atingem as tolerâncias previamente definidas de operação, entrega e tempo de decisão. Reportar onde nenhuma configuração atende aos requisitos e quanto custa ampliar o catálogo. A conclusão sobre escala depende de medições em várias dimensões de rede.

Comparar explicitamente com [COMMELEC](https://www.sciencedirect.com/science/article/pii/S0378779615000905), [OPF multinível](https://arxiv.org/abs/2003.00333) e [flexibilidade temporal com restrições de rede](https://ieeexplore.ieee.org/document/9295337/). O [plano de supervisão com LLMs](../hierarchical-training.md) descreve as ablações para o caso de haver evidência de benefício.
