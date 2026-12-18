# C1 · Volt-Var e Volt-Watt em inversores fotovoltaicos

Conferência · Projeto futuro · [Índice de publicações](README.md) · [Integração no nó](j3-node.md)

**Título provisório** — *Adaptive Volt-Var and Volt-Watt Control for Photovoltaic Inverters in Unbalanced Distribution Networks*

**Pergunta.** Em que condições a seleção de curvas locais reduz a sobretensão sem aumentar desnecessariamente o corte de geração, a corrente ou o desequilíbrio?

**Interesse do produtor.** Para a mesma disponibilidade solar e os mesmos limites de exportação, medir quanto cada curva reduz a sobretensão e quantos kWh adicionais deixa de produzir. Separar o corte obrigatório do corte adicional que o produtor poderia negociar em J3.

## Contribuições propostas

1. Parametrizar conjuntamente a injeção ou absorção de Q e a limitação de geração por tensão. Comparar prioridades de P e Q quando a capacidade do inversor satura.
2. Quantificar o compromisso entre tensão, VUF e energia cortada em circuitos com PV monofásico e trifásico. Separar o benefício da calibração fixa do benefício de adaptar as curvas.
3. Entregar um catálogo pequeno de curvas com condições de uso e resposta conhecida para que o nó possa selecionar uma configuração sem controlar cada inversor diretamente.

## Cenário e método

Criar uma variante identificada do cenário de alta penetração solar. Preservar o 5bus_v3 original, cujo PV não permite corte. Especificar quais inversores aderem ao controle, potência nominal, fases, margem de Q, resolução de medição e permissão de reduzir a geração. Começar com BESS ociosa e recarga fixa. Repetir com a BESS econômica congelada como teste de interação.

Usar tensão pré-ação por fase. Representar geração disponível por magnitude positiva e converter para P negativo na interface de importação. Volt-Watt limita a geração disponível. A [regra existente para armazenamento](../../controllers/rules.py) permite também carregar a bateria durante sobretensão e exige implementação própria para PV. Verificar a capacidade aparente em cada fase após aplicar as curvas.

Calibrar pontos de quebra, banda morta e inclinações em dados de treino. Restringir candidatos a curvas admissíveis no cenário. Escolher em validação a curva de menor corte que cumpra o critério de tensão declarado. Se nenhuma cumprir, mostrar a fronteira entre corte e violação. Para adaptação, selecionar apenas entre curvas já verificadas com informações causais e registrar a frequência de troca.

## Experimentos e figuras

| Ensaio | Comparação | Medida decisiva |
|---|---|---|
| P1 · Referências | Fator de potência unitário, fixo absorvente, Volt-Var, Volt-Watt e combinação fixa | Máxima tensão, duração e excesso de sobretensão, energia cortada e VUF |
| P2 · Calibração | Curva fixa de referência, melhor curva fixa calibrada e seleção adaptativa | Redução adicional de excesso para o mesmo corte. Mostrar fronteira e intervalos de saturação |
| P3 · Sensibilidade | Variar penetração PV, distribuição por fase, relação kVA/kWp e prioridade P/Q | Condições em que o corte se torna necessário, fase crítica e perdas |
| P4 · Robustez | Erro de tensão, atraso, variação rápida de irradiância e mudança de curva | Oscilação entre passos, violações após troca e frequência de atuação. Repetir situações críticas em OpenDSS |

Uma série de 15 minutos permite avaliar energia e desempenho quase estático. Para alegar estabilidade dinâmica ou tempos de resposta do inversor, acrescentar estudo com resolução e modelo adequados. A [experiência de campo do NREL](https://www.nrel.gov/docs/fy19osti/72298.pdf) orienta a comparação entre regulação e corte. Não extrapolar suas parametrizações para o cenário suíço.

## Entrega para J3

Publicar para cada configuração o identificador, fases, pontos das curvas, prioridade, duração mínima e condição de contingência. A oferta informa geração prevista, pares P/Q possíveis sob essa previsão, corte esperado e validade. O relatório separa redução voluntária de indisponibilidade solar.

**Critério de conclusão.** Reproduzir o comportamento de cada curva a partir do cadastro e de uma sequência de tensões, incluindo saturação. Se a adaptação não superar a melhor curva fixa, reportar esse limite e rever o título. A decisão conjunta entre PV, bateria e veículos pertence ao artigo nodal.
