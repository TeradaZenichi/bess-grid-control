# Informação compartilhada e emissões de GEE

[Plano dos artigos](papers/README.md) · [Contrato](hierarchical-control.md) · [Notação](notation.md) · [Interesses individuais](stakeholders.md)

**Decisão de escopo.** J1, J2 e C1 mantêm observações, objetivos e avaliações locais sem sinais ou métricas de gases de efeito estufa (GEE). Em J3 e J4, testar se coordenadores conseguem reduzir emissões usando as mesmas políticas locais congeladas. Apenas os coordenadores recebem informação ambiental.

## 1. Quanto cada coordenador pode observar?

O perfil de acesso vale por conexão. Em J3, o observador é o nó e o prestador é um dispositivo ou agregador. Em J4, o observador é a rede e o prestador é um nó. Em todos os perfis, o observador conserva seus sensores, o cadastro físico mínimo, os limites C, os compromissos vigentes e a medição necessária para conferir a entrega. As diferenças abaixo tratam do que ele pode conhecer do prestador.

| Perfil | Dados visíveis ao superior | Como decidir |
|---|---|---|
| I1 · Full information | Estados, modelos, custos e previsões causais do prestador, inclusive recursos internos do nó em J4 | Referência de simulação com acesso privilegiado. Sem dados pessoais identificáveis ou realizações futuras |
| I2 · Aggregated information | Referência, opções completas de P/Q, validade, preço, recuperação e incerteza na conexão | Selecionar uma trajetória. O nó preserva a alocação interna perante a rede |
| I3 · Limited information | Faixa viável instantânea, preço para o passo e execução medida | Consultar um alvo para o passo. O prestador verifica efeitos futuros localmente antes de aceitar |
| I4 · Minimal information | Pedido recebido, aceite ou recusa e entrega medida | Enviar um alvo sem consultar capacidade. O prestador decide com seu estado privado. Sem catálogo ou contraproposta |

**Perfil inicial recomendado para integração — I2.** Em I2–I4, manter localmente SoC, modelo de desgaste, previsões internas do PV, sessões e horários individuais dos veículos, custos privados e pesos das políticas. A rede recebe os dados do transformador e preserva seu próprio modelo elétrico. O registro completo para avaliação fica separado da entrada dos agentes, inclusive durante treinamento e supervisão por LLM.

Variar o perfil de uma interface por vez. Fixar políticas, condições iniciais, cenários, acesso às medições próprias e número de consultas. Comparar I2–I4 primeiro com o mesmo pedido e a mesma regra de pagamento. Se I1 também trocar o método de despacho, identificar esse efeito separadamente. Em I4 usar alvos absolutos, pois a referência privada pode ser desconhecida.

**Métricas.** Registrar campos e bytes por decisão, frequência, duração do histórico acessível, recusas, falhas após aceite, custo, violações e recuperação. Para avaliar exposição indireta, estimar o SoC ou a energia pendente a partir do histórico permitido em dias de teste separados. Comparar o erro absoluto médio com um estimador que usa apenas dados públicos e medições próprias. Uma faixa estreita ou recusas repetidas podem revelar o estado interno. Reduzir mensagens não garante privacidade formal.

## 2. Como contabilizar emissões em J3 e J4?

Ver a [seleção de fontes e o preparo da série suíça](carbon-data.md) para os anos de 2023 e 2024.

Começar com emissões operacionais associadas à eletricidade importada, intensidade média temporal e exportação sem crédito. Para uma fronteira fixa e uma janela de avaliação $\mathcal W$, usar

$$
G^{\text{op}}=\sum_{t\in\mathcal W}\rho_t^{\text{grid}}\max(P_t^{\text{meas}},0)\,\Delta t,
\qquad
\Delta G=G^{\text{ref}}-G^{\text{op}}.
$$

Em J3 usar $P_{n,t}^{\text{meas}}$ no transformador. Em J4 recalcular na subestação. Não somar os inventários nodais ao da rede nem acrescentar perdas já refletidas no medidor. Importação e exportação simultâneas em nós diferentes podem se compensar na subestação. Por exemplo, com 100 kW importados e 60 kW exportados por outro nó, a importação líquida antes das perdas é 40 kW.

Fixar fonte, área geográfica, ano, unidade, fuso, resolução e regra para lacunas antes dos testes. Na decisão, usar apenas previsões disponíveis naquele instante. Na avaliação, aplicar a série realizada aos dois cenários. Sem previsão histórica, definir uma previsão causal e identificar qualquer série sintética. A diferença de inventários com intensidade média não demonstra emissões marginais evitadas.

## 3. Ensaios ambientais

**J3 · Coordenação local.** Repetir a operação econômica do nó com um preço de carbono crescente, começando em zero. Minimizar

$$
J_{n,o}^{\text{env}}=J_{n,o}+\pi^{\text{carbon}}\widehat G_{n,o}^{\text{op}}.
$$

O nó estima emissões para cada combinação de ofertas. O preço de carbono é um peso de decisão. Os dispositivos recebem pedidos e remuneração em CHF pelo serviço. Comparar deslocamento da carga, emissões, custo adicional e saldos individuais, inclusive quando tarifa e intensidade de carbono favorecem horários opostos.

**J4 · Coordenação da rede.** Comparar operação econômica, decisões ambientais independentes dos nós e coordenação sob um orçamento na subestação. Minimizar o custo de rede sob $\widehat G^{\text{op}}\leq B^{\text{carbon}}$. A cada passo descontar as emissões já contabilizadas e reservar orçamento para o restante da janela. Usar I2 como ponto de partida. Em uma variante, enviar orçamentos locais e conferir o resultado global no medidor da rede. Registrar separadamente inviabilidade prevista e excesso realizado. Preservar segurança e compromissos firmes quando a meta ambiental for inviável.

**Comparação comum.** Fixar cenário de cooperação, perfil de informação, limites, tarifa, estado inicial e pedidos externos. Alterar apenas o incentivo ou orçamento ambiental. Incluir recuperação de recargas e igualar a energia terminal da bateria ou publicar o desvio. Reportar kg CO₂e, custo em CHF antes do peso ambiental, qualidade elétrica, atendimento de prazos e custo incremental por kg CO₂e reduzido apenas quando $\Delta G>0$. Depois repetir o contraste com I3 e I4 para medir o custo da menor visibilidade.
