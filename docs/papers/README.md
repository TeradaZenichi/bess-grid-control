# Plano de publicações sobre controle hierárquico

16/12/2026 · Quatro artigos de revista (J1–J4) e um de conferência (C1). Os identificadores indicam a linha científica, sem impor a ordem de submissão. Os títulos e as contribuições são propostas a validar.

**Este repositório desenvolve [J1 — BESS](j1-bess.md).** Os outros quatro planos registram as interfaces e os experimentos previstos para projetos separados. A versão atual substitui, para fins de planejamento, a sequência histórica que previa uma revisão como quinto trabalho. Uma eventual revisão fica fora destes cinco artigos.

## Pergunta da tese

Quais informações e decisões precisam ser compartilhadas para que recursos locais autônomos prestem serviços trifásicos de forma coordenada, com desempenho próximo ao despacho conjunto? A resposta deve considerar o custo, a qualidade elétrica, os compromissos dos usuários e o esforço de coordenação.

| Plano | Unidade de decisão | Principal comparação | Entrega reutilizável |
|---|---|---|---|
| [J1 · BESS](j1-bess.md) | P/Q por fase e trajetória do SoC | MPC com regra versus correção residual com restrição de tensão | BESS autônomo com limites opcionais de P e relatório de execução |
| [C1 · PV](c1-pv.md) | Curvas Volt-Var e Volt-Watt | Curvas fixas, otimizadas e adaptativas | Biblioteca de curvas e disponibilidade de P/Q |
| [J2 · EV](j2-ev.md) | Potência por sessão ao longo do tempo | Adiamento nominal versus flexibilidade recuperável sob incerteza | Agregador com prazos e oferta de recuperação |
| [J3 · Nó](j3-node.md) | Distribuição de serviços entre recursos | Preço, envelopes e trajetórias com compromissos | Nó que oferece perfis no transformador |
| [J4 · Rede](j4-network.md) | Repartição de recursos entre nós | Coordenação agregada versus despacho conjunto | Relação entre desempenho, informação e escala |

## Dependências e ordem de execução

1. **Começar em J1.** Validar autonomia e testar limites operacionais (C) separadamente. Fixar sinais, unidades, instantes e distinção entre base, proposta e execução.
2. **Conduzir C1 e J2 em paralelo quando possível.** Reutilizar o contrato e os casos de teste. Cada trabalho precisa de uma referência própria e pode avançar sem um coordenador treinado.
3. **Integrar em J3.** Acrescentar negociação de serviços (D) e comparar C com C + D. Fixar versões dos três controladores. Uma regra provisória permite depuração enquanto um agente está em desenvolvimento. Identificar substituições nos resultados. Verificar no medidor do transformador a entrega de cada perfil agregado.
4. **Escalar em J4.** Reproduzir o nó em posições eletricamente distintas, criar restrições compartilhadas e variar o conteúdo das ofertas. O experimento de escala exige mais de um nó com flexibilidade controlável.

| Trabalho | O que fica fora da alegação principal |
|---|---|
| J1 | Mudanças nos perfis EV/PV são perturbações. A coordenação desses recursos será medida em J3. |
| C1 | A qualidade das curvas é avaliada no inversor e na rede local. A escolha conjunta de serviços compete a J3. |
| J2 | O efeito sobre usuários é medido por sessão. O ganho de repartir capacidade com o BESS pertence a J3. |
| J3 | Resolver um conflito dentro de T4 não demonstra escalabilidade entre alimentadores. |
| J4 | Manter os agentes locais fixos para atribuir o efeito à agregação e à coordenação entre nós. |

## Protocolo comum e evidências

- [Contrato entre níveis](../hierarchical-control.md) define mensagens, fronteiras de medição, sinais e validade. [Treinamento hierárquico](../hierarchical-training.md) detalha os conflitos e as variantes com LLMs. [Literatura e validação](../hierarchical-validation.md) reúne as referências e o protocolo comum.
- Para cada artigo, registrar cenário, versões dos controladores, dados disponíveis na decisão, horizonte, sementes, critérios de seleção e métricas antes do ensaio final. Distinguir resultados de pilotos, referências recalculadas e resultados definitivos.
- Reutilizar os artefatos identificando sua origem. Informar quando dados, cenário ou experimentos forem compartilhados e explicitar a nova pergunta. Os relatórios dos trabalhos anteriores servem de evidência de origem, sem reapresentar resultados antigos como novas contribuições.
- Documentar também resultados negativos. Se a regra empatar com o agente aprendido ou se a LLM apenas interpretar instruções, delimitar a conclusão ao que a comparação sustenta.
