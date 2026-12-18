# Operador do BESS · plano de implementação para J3 e J4

[J1](papers/j1-bess.md) · [Contrato](hierarchical-control.md) · [Notação](notation.md) · [Interesses](stakeholders.md) · [Privacidade](privacy-emissions.md)

**Objetivo.** Entregar um BESS que opere sozinho, consiga cotar serviços, decida se aceita um pedido, cumpra o compromisso e confira o pagamento. Desenvolver a interface neste repositório, com um comprador simulado. Manter a campanha autônoma de J1 reproduzível e avaliar a negociação separadamente em J3.

## 1. Quem opera e quem paga

Consultar a [especificação matemática dos contratos do BESS](bess-contract-implementation.md) para as equações, alterações por arquivo e testes de C e P0–P6.

| Papel | Responsabilidade | Informação que cruza a fronteira |
|---|---|---|
| Proprietário ou gestor do BESS | Define política de participação, custo de desgaste, reserva de energia, preço mínimo e permissões. O controlador executa essa política | Ao nó, oferece perfis no terminal CA e comunica decisão, entrega e desvios |
| Operador nodal em J3 | Compra serviços compatíveis, verifica o transformador e liquida cada contrato local | À rede, fornece apenas o agregado do nó em I2 |
| Operador da distribuição em J4 | Coordena nós, valida restrições compartilhadas e mede o intercâmbio na subestação | Ao operador externo, informa capacidade, entrega, desvios e resultado ambiental agregado |
| Operador externo opcional | Define necessidade, fronteira de medição, prazo, tolerância, orçamento e remuneração | Um roteiro envia pedidos à rede. Não acessa o estado da bateria |

O primeiro cenário mantém o titular da bateria responsável pela conta de T4. Para proprietários distintos, definir antes de cotar qual tarifa ou acordo atribui ao BESS a energia trocada no terminal. Cobrar a conta inteira de T4 do proprietário independente distorceria seu incentivo. Sem regra de atribuição, publicar somente o efeito econômico no nó.

## 2. Estado atual e primeira entrega

- [BaseController](../controllers/base.py) fornece estado, faixa de um passo com Q nulo e relatório após a ação. SoC, energia disponível, perdas e diagnósticos ficam no registro privado.
- [PowerLimits e plan](../controllers/mpc/node_cost.py) aceitam faixas C que contêm zero. O LP retorna P total ao longo do horizonte. [EconomicMPC](../controllers/mpc/grid.py) aplica o primeiro passo. [O residual](../controllers/residual_sac/collector.py) redistribui P e escolhe Q por fase.
- **Primeiro serviço proposto:** seguir uma trajetória de P total no terminal CA, com passos de 15 minutos. P positivo carrega. O residual conserva liberdade por fase. Não prometer Q, VUF, reserva ou entrega no transformador sem ensaio específico.

O primeiro incremento implementável é uma cotação sem compromisso. Comparar referência e alternativa sem modificar o despacho real. Só habilitar aceite depois de demonstrar seguimento e recuperação em malha fechada.

## 3. Ordem de implementação

| Etapa | Onde e como implementar | Critério de aceite |
|---|---|---|
| P0 · Referência reproduzível | Em [node_cost.py](../controllers/mpc/node_cost.py), expor em função auxiliar o resultado do LP, custo por parcela e viabilidade. Preservar a saída atual de `plan()`. Guardar estado, previsões disponíveis, tarifas, limites C e compromissos anteriores | Sem D, mesmas ações e custos da referência. Uma cotação não altera SoC, histórico, pesos ou janelas |
| P1 · Oferta | Criar `controllers/mpc/flexibility.py` para funções de cotação e resposta. Resolver o mesmo horizonte com e sem o perfil pedido. Incluir recuperação, desgaste e ajuste terminal. Devolver recusa se o LP for inviável antes de acessar a solução | Oferta igual à referência tem custo incremental zero. Testar descarga perto do SoC mínimo e pedido além do horizonte |
| P2 · Privacidade e preço | Montar mensagens I2 por lista explícita de campos. Oferecer alternativas indivisíveis com referência, validade, prazo de recuperação, preço em CHF e incerteza. Manter o custo privado em S3. Começar com preço pedido igual ao piso econômico, sem margem | Um teste compara as chaves públicas, inclusive em recusas. Nenhuma mensagem expõe SoC, trajetória de energia interna ou custo privado |
| P3 · Decisão e reserva | Revalidar pedido, estado, pagamento, prazo e compromissos. Registrar aceite por identificador e reservar a trajetória. Uma contraproposta requer nova seleção | Pedido repetido devolve a mesma decisão sem reservar duas vezes. Rejeitar oferta vencida, conflito energético e valor abaixo do piso em S3 |
| P4 · Execução | Aplicar compromissos ativos no MPC nomeado e em lote. Replanejar a cada passo. Manter ator congelado. Verificar a soma de P após execução e atualizar a previsão de recuperação | Conferir todos os passos, inclusive saturação, expiração e retomada autônoma. Com conflito entre C e D, preservar segurança, comunicar indisponibilidade e registrar o déficit |
| P5 · Verificação e liquidação | Adaptar `report()` ao contrato externo. O comprador calcula o pagamento, o prestador reconcilia e registra o saldo por pedido. Usar `settle_service()` separado do ajuste terminal de SoC chamado `settlement()` no SAC | Uma entrega recebe no máximo um pagamento. Dado ausente gera pendência. Fechar os saldos de comprador e prestador |
| P6 · Integração | Criar comprador por roteiro em `tests/test_bess_flexibility.py`. Repetir com MPC puro e MPC + residual. Depois substituir o roteiro pelo nó de J3. Em J4 substituir o emissor de pedidos ao nó pela rede | Mesmo protocolo e políticas locais congeladas. Demonstrar os cenários S1–S3 e medir custo, erro, recuperação, mensagens e saldo |

### Como impor D sem alterar C

Manter os limites físicos e C nos limites individuais de carga e descarga. Para cada passo confirmado, adicionar ao LP a faixa do compromisso sobre a diferença entre carga e descarga. Com alvo de −20 kW e tolerância de 0,5 kW, exigir de −20,5 a −19,5 kW líquidos. Uma faixa C de −40 a +10 kW, sozinha, também permite ficar ocioso.

Verificar carga e descarga simultâneas na solução do LP e a energia efetivamente consumida pelas perdas do residual. Um plano de potência líquida pode superestimar a energia disponível. Antes de vender um perfil, reproduzir os passos com o modelo físico e a política congelada, usando apenas previsões causais. Se falhar, reduzir a oferta ou recusar. Não interpretar essa triagem como garantia contra erro de previsão.

Se o pedido ou sua recuperação ultrapassar o horizonte validado, recusar a cotação inicial. Se surgir uma incompatibilidade após aceite, tentar um novo plano com os compromissos restantes, registrar o serviço afetado e evitar apagar obrigações futuras silenciosamente.

## 4. Ensaio mínimo de ponta a ponta

1. Com C de −40 a +10 kW, fixar uma referência de +10 kW por quatro passos. Identificar a referência e a janela antes de consultar o recurso.
2. O nó pede redução de 30 kW em relação à referência. O alvo absoluto é −20 kW durante uma hora. No terminal são 20 kWh de descarga e 30 kWh de redução frente à referência. Usar o alvo absoluto para verificar seguimento.
3. Simular o mesmo estado com e sem serviço, incluindo recuperação. Com custos ilustrativos de 16,50 e 20,50 CHF, o piso é 4 CHF. Em S3 testar 3,99 CHF e 4 CHF em execuções independentes. Só a segunda pode ser aceita se viável.
4. Fixar referência, identificação da opção, tolerância e pagamento no aceite. Executar quatro passos e registrar P solicitado, comandado e executado. Medir a recuperação posterior sem substituir a referência acordada por previsões atualizadas.
5. Na regra experimental inicial, pagar o valor fixo se todos os passos atenderem à tolerância. Com desvio confirmado, pagar zero. Separar causas físicas, mudança de C e falha de medição. Apurar o saldo realizado usando uma simulação autônoma pareada com os mesmos dados exógenos.

Manter [test_controller_messages.py](../tests/test_controller_messages.py) e [test_dispatch_metrics.py](../tests/test_dispatch_metrics.py) como regressões. Rodar a suíte com `.venv\Scripts\python.exe -m unittest discover -s tests` após cada incremento. Em P6 publicar erro máximo em kW, energia não entregue em kWh, SoC final, tempo por cotação, custo incremental previsto e realizado e pagamentos em CHF.

## 5. Fundamentação e limites

| Referência | Decisão apoiada | Adaptação a validar |
|---|---|---|
| [Bernstein et al., COMMELEC, parte I](https://infoscience.epfl.ch/record/207742/files/2015%20-%20COMMELEC%20-%20Part%20I_1.pdf) | Separar capacidade elétrica anunciada, custo e incerteza da execução | P1–P2 começam com um catálogo temporal de P total e preço público em vez de uma região P/Q completa |
| [Zheng et al., Energy Storage State-of-Charge Market Model](https://arxiv.org/abs/2207.07221) | O valor da flexibilidade depende do estado de carga | P1 usa duas soluções do MPC local para estimar o custo incremental. Não reproduz o mecanismo de mercado do artigo |
| [Qi, Zheng e Xu, Chance-Constrained Energy Storage Pricing](https://arxiv.org/abs/2407.07068) | Incorporar incerteza ao estudar o custo de oportunidade | P4 mede a diferença entre custo previsto e realizado antes de propor prêmio de risco |
| [USEF, Flexibility Trading Protocol 1.01, seção 2](https://www.usef.energy/app/uploads/2020/01/USEF-Flex-Trading-Protocol-Specifications-1.01.pdf#page=18) | Vincular solicitação, oferta, ordem e referência de liquidação | P3 e P5 convertem pedidos relativos em alvos absolutos. O contrato local não reivindica conformidade com USEF |
| [JRC, avaliação da resposta da demanda, metodologia](https://publications.jrc.ec.europa.eu/repository/bitstream/JRC101191/ldna27998enn.pdf#page=17) | Medir a redução contra uma referência definida e verificar a entrega antes de remunerar | P5 separa potência absoluta, redução relativa e entrega no transformador |

Preço sem margem, pagamento integral ou zero, níveis I1–I4 e comparação S1–S3 são escolhas experimentais. Não pressupõem regras de um mercado suíço. Os sinais de GEE permanecem em [J3 e J4](privacy-emissions.md). O operador do BESS avalia o serviço pelo contrato recebido.
