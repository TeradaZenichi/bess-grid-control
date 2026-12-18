# Intensidade de carbono da eletricidade suíça · J3 e J4

## Escolha da série

Estimar a intensidade média da eletricidade consumida na zona CH, incluindo intercâmbios internacionais. Usar a tarifa de Zurique para custos e o mix físico nacional para emissões. A série representa um cenário nacional aplicado à rede simulada, sem atribuir um fator específico ao produto tarifário da ewz. A [análise suíça publicada em Energy](https://doi.org/10.1016/j.energy.2024.133398) discute o tratamento horário do comércio internacional.

| Fonte | Papel proposto | Limitação |
|---|---|---|
| [Electricity Maps](https://app.electricitymaps.com/docs/concepts/flow-tracing) | Primeira opção. Selecionar CH, consumo com rastreamento de fluxos, intensidade horária. Registrar a variante [dos fatores de emissão](https://app.electricitymaps.com/docs/concepts/emission-factors) | [Acesso acadêmico](https://help.electricitymaps.com/en/articles/13168512-academic-data-access-and-availability) sujeito a aprovação. Confirmar cobertura horária e campos antes de adotar. Não redistribuir os arquivos acadêmicos |
| [Horocarbon · Universidade de Genebra](https://horocarbon.ch/mix.php) | Comparação metodológica suíça. Verificar unidade, fronteira e tratamento das importações antes de comparar magnitudes | [Catálogo](https://horocarbon.ch/shop.php) pago. Identificado 2023, sem confirmação de 2024. O painel informa atraso de dois dias |
| [Swissgrid](https://www.swissgrid.ch/en/home/operation/grid-data/generation.html) | Conferir consumo e produção nacionais em 2023 e 2024. Usar consumo nacional como peso na média anual de CH | Os balanços de energia sozinhos não fornecem fatores horários de emissão |
| [ECON-PowerCI](https://www.nature.com/articles/s41597-025-05978-7) | Possível controle diário após conferir cobertura CH e equivalência de gases e unidades | A resolução diária elimina o incentivo para deslocar consumo entre horas do mesmo dia |

Para o inventário de operação, priorizar fatores diretos se o produto CH os disponibilizar em CO₂e. Avaliar ciclo de vida separadamente. Se o CSV trouxer apenas ciclo de vida, identificar o resultado como pegada de ciclo de vida da eletricidade consumida. Nunca converter CO₂ em CO₂e apenas mudando o cabeçalho. Não concatenar anos com métodos distintos.

## Compatibilidade do caso 5bus_v3

Usar a coluna timestamp de [ewz_2023_2024.csv](../data/switzerland/prices/ewz_2023_2024.csv) como índice mestre. Os anos seguem Europe/Zurich. Processar e gravar em UTC, com intervalo fechado à esquerda. O arquivo atual tem 70.176 instantes únicos espaçados de 900 s.

| Ano local | Primeiro passo UTC | Último passo UTC | Horas | Passos |
|---|---|---|---:|---:|
| 2023 | 2022-12-31 23:00 | 2023-12-31 22:45 | 8.760 | 35.040 |
| 2024 | 2023-12-31 23:00 | 2024-12-31 22:45 | 8.784 | 35.136 |

1. Obter 17.544 horas, inclusive a primeira hora UTC indicada na tabela. Para arquivos por ano UTC, incluir o final de 2022. Obter histórico adicional para inicializar previsões, se necessário.
2. Conferir se o rótulo identifica início ou fim da hora. Normalizar para início UTC. Rejeitar duplicatas, lacunas e valores não finitos. Guardar os indicadores de estimativa do provedor quando disponíveis.
3. Converter g CO₂e/kWh em kg CO₂e/kWh dividindo por 1.000. Repetir a intensidade nos quatro passos da mesma hora. Não dividir o fator por quatro. Em cada passo, multiplicar kW importados por 0,25 h e pelo fator em kg CO₂e/kWh.
4. Verificar igualdade exata dos índices, 29 de fevereiro, dias locais de 92 e 100 passos e conservação do inventário horário. Exemplo sintético com 100 g CO₂e/kWh e 10 kW por uma hora resulta em 1 kg CO₂e.

## Arquivos propostos e uso causal

- Série histórica de avaliação em `data/switzerland/carbon/ch_2023_2024.csv` com `timestamp,carbon_intensity_kgco2e_per_kwh`. Arquivo local sujeito à licença. Versionar o preparo, a descrição, os testes sintéticos e os hashes permitidos.
- Manifesto com provedor, zona, data de extração, versão, unidade original, fronteira, resolução, fuso, convenção temporal, licença, qualidade e lacunas. Não preencher falhas com médias sem um ensaio separado.
- Previsões separadas com `issued_at,available_at,target_timestamp,carbon_forecast_kgco2e_per_kwh`. Usar apenas valores disponíveis até a decisão. Sem arquivo histórico de previsões, testar persistência semanal com atraso de publicação explícito. Uma série revisada com atraso simulado continua sendo uma aproximação. Reservar previsão perfeita para comparação.
- Em 2023 ajustar a previsão nas janelas de treino e selecionar nas de validação. Congelar o modelo antes do teste contínuo de 2024. Comparar erro por horizonte e custo de decisões sob previsão imperfeita.

Aplicar o [protocolo ambiental](privacy-emissions.md) no transformador em J3 e na subestação em J4. Não expor a série ao BESS, PV ou EVSE. A série média mede variação do inventário atribuído ao consumo. Uma alegação de emissões marginais evitadas exigiria outra análise.
