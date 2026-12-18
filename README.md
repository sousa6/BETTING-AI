# Betting-AI

Análise diária de apostas de futebol (resultado 1X2) que envia para o **Telegram** as apostas com valor e a
**stake** (percentagem da banca) de cada uma. Usa o mesmo modelo LLM e o mesmo bot do Telegram do U23 Scout.

## O que faz, todos os dias

```
Resultados das ligas (football-data.co.uk: golos + xG, época atual e anterior)
  → modelo de golos (Poisson + Dixon-Coles, jogos recentes pesam mais) → probabilidades 1X2
  → padrões: tabela, forma (últimos 6), casa/fora, golos por jogo, +2,5 golos, ambas marcam, confrontos diretos
  → nível dos adversários dos últimos 6 jogos (forte/médio/fraco) e pontos acima/abaixo do esperado contra eles
  → táticas e jogos a meio da semana (placar e resumos da ESPN): perfil das duas equipas, no máximo um registo
    contra o perfil do adversário e a carga dos habituais depois de um jogo europeu ou de taça (só contexto; ver
    «Táticas» e «Jogos a meio da semana»)
  → odds da Betclic dos jogos das próximas 24 h (ou de um dia, com --day): resultado (1X2) e, na página de cada
    jogo, handicap europeu, resultado ao intervalo, golos (mais/menos) e ambas marcam
  → odds 1X2 da Betano (para escolher a casa que paga mais)
  → cantos da Betclic (um pedido por jogo) + modelo de cantos; preço de cantos da Pinnacle só para os 3 jogos de
    maior valor aparente (ver «Cantos»)
  → preço justo: odds da Pinnacle sem margem (resultado e linha de golos, pela The Odds API)
  → valor: probabilidade da Pinnacle × melhor odd − 1 ≥ 2% (até 10 apostas por dia, as de maior valor)
  → as 13 melhores candidatas: notícias do jogo e das ausências de cada equipa (Bing News), contexto da ESPN nos jogos
    sem histórico (ver «Contexto das taças e ligas sem histórico») + análise do LLM (confirma, reduz ou retira)
  → stake: 1/4 de Kelly, máx. 3% por aposta e 10% por dia
  → com menos de 3 apostas, junta as que têm valor positivo mas abaixo de 2% ("complemento", 0,5% da banca); nenhuma
    aposta de valor sai sem valor esperado positivo
  → solução do dia (🎯, todos os dias): a melhor aposta de valor ou, sem nenhuma, a seleção mais perto do preço justo
    da Pinnacle, com a leitura tática do jogo e stake mínima (ver «Solução do dia»)
  → estratégia do dia: as apostas da lista vistas em conjunto (hipótese de acabar o dia com lucro, pior e melhor caso)
  → relatório no Telegram (uma vez por dia, em várias mensagens) + registo das apostas e do plano para medir o
    resultado
```

### De onde vem a probabilidade: a Pinnacle
A Pinnacle não limita apostadores profissionais, por isso as suas odds são as mais afinadas do mercado. O backtest
(`scripts/backtest_sharp.py`: 14 601 jogos das 6 ligas, de 2019/20 a 2025/26, com as odds do football-data)
mostra que:
- a probabilidade da Pinnacle sem margem bate certo com a realidade (favoritos: 66,9% de acertos, 66,0% esperados);
- o nosso modelo de golos não sabe mais do que o mercado (nos golos, log loss 0,6735 contra 0,6645 do mercado,
  `scripts/check_markets.py`);
- apostar só numa casa (ou na melhor de 3) quando a odd bate a Pinnacle quase nunca acontece e não dá lucro;
  com a melhor odd entre ~40 casas dá: 67% de acertos e +2,75% por aposta nos favoritos (odd 1,25–1,85).

Por isso o valor de uma aposta mede-se contra a Pinnacle: `odd × probabilidade da Pinnacle − 1`. Para o handicap, o
intervalo e ambas marcam, ajustam-se os golos esperados até reproduzirem os preços da Pinnacle e lê-se a
probabilidade na matriz de resultados (`src/betai/sharp.py`). Sem odds da Pinnacle para um jogo, volta-se à mistura
antiga (50% modelo + 50% odds da casa sem margem, ignorando discordâncias acima de 15 pontos) e o relatório avisa.
O LLM lê as notícias e só pode **manter**, **reduzir a metade** ou **retirar** uma aposta, nunca aumentar.

Medido a 11/12/2026 em 100 jogos: a margem da Betclic no 1X2 é de 10,6%, a da Betano 7,8% e a da Pinnacle 4,2%; a
Betano paga mais em 3 de cada 4 seleções. Mesmo assim, só ~2% das seleções batiam a Pinnacle: dias sem apostas com
valor são normais.

### Taças e competições europeias
A secção `cups` do `config.yaml` junta as taças (Taça de Portugal, Taça do Rei, Taça da Liga Inglesa, Taça de Inglaterra,
Taça de Itália, Taça de França, Taça dos Países Baixos) e as três competições europeias. Regras próprias:
- **Sem modelo**: juntam equipas de várias divisões e o football-data não as tem. Cada aposta mede-se só contra a
  Pinnacle, em todos os mercados dos campeonatos menos os cantos (ela não os dá nas taças).
- **Sem preço da Pinnacle não há aposta**: a The Odds API não tem a Taça de Portugal nem a dos Países Baixos; os jogos
  delas são só contados no relatório.
- **90 minutos**: as apostas não contam o prolongamento. O placar da ESPN conta-o, por isso um jogo com prolongamento
  liquida-se com a soma das duas primeiras partes (`EspnScores.regular_time`).
- **Créditos**: um pedido grátis diz se a taça tem jogos na janela; só então se pedem as odds (2 créditos, 3 no GitHub).
- Sem backtest próprio nem CLV (o football-data não tem odds de fecho das taças).

### Ligas sem histórico
A secção `market_leagues` do `config.yaml` junta campeonatos que o football-data não tem nos ficheiros que usamos (por
agora a Liga Saudita). Seguem as regras das taças: sem modelo, sem CLV e sem cantos, só com o preço da Pinnacle. Para
juntar outra bastam a chave na The Odds API, o número na Betclic, o caminho na Betano e a liga na ESPN.

### Contexto das taças e ligas sem histórico
Sem dados do football-data, a explicação destas apostas só podia falar do preço. `src/betai/espn_match.py` lê na ESPN,
só para as apostas que vão a análise: a forma e os golos nas competições da época que a ESPN tem (sem particulares), a
tabela
(só se as duas equipas estiverem na mesma), os confrontos diretos, a formação e a posse dos últimos 5 jogos e o último
jogo de cada equipa. São ~14 pedidos grátis por jogo, até 400 por execução. O jogo é encontrado pela hora e pelos
nomes; em caso de dúvida, fica sem contexto. É só explicação: não muda a probabilidade, o valor nem a stake.

### Solução do dia
O relatório dá sempre uma aposta concreta, logo depois do resumo (`src/betai/solution.py`):
1. **Com apostas de valor**: a de maior lucro esperado (stake × valor). A lista não muda.
2. **Sem elas**: de todos os jogos com preço da Pinnacle e todos os mercados, a seleção com hipótese ≥ 50% e odd ≥ 1,30
   mais perto do preço justo (a que a casa cobra menos). O valor pode ser ≤ 0: o relatório diz quanto a casa cobra a
   mais, e a stake é a mínima (0,5% da banca). As 3 primeiras passam pelas notícias; uma desaconselhada dá a vez à
   seguinte.
3. **Sem nenhum preço da Pinnacle** (ex.: só Taça de Portugal): o resultado para que a leitura tática inclina, à melhor
   odd das casas; o valor não se mede.

A leitura tática do jogo (inclinação para a casa, o empate ou fora) só desempata: soma 1 ponto ao valor quando a aposta
ganha mais vezes nos resultados típicos dessa inclinação e tira-o quando ganha menos (vale para qualquer mercado de
golos; os cantos não dependem dela). Não pesa mais porque nos testes com jogos passados não acrescentou ao preço da
Pinnacle. O bloco 🎯 mostra porquê esta, o preço com honestidade, a leitura (encaixe, transições, bolas paradas,
jogadores, ausências) e as notícias. A solução fica registada à parte (`"solution": true`), fora dos totais e do CLV
das apostas de valor, e o balanço da noite mostra o resultado dela. Opções `strategy.solution_*` no `config.yaml`.

### Leitura de todos os jogos analisados
Cada jogo analisado, **com ou sem aposta**, leva uma leitura curta no relatório (`src/betai/game_reader.py`): construção e
pressão, transições, bolas paradas, jogadores, ausências e o encaixe (o guião provável e o que o pode mudar).
- **Odds**: a melhor de cada resultado na Betclic e na Betano. Os jogos sem preço da Pinnacle (ex.: Taça de Portugal)
  também entram, com a hipótese média das casas sem margem; não são apostas, porque falta o preço que diz se há valor.
- **Dados** (`src/betai/style.py`): os últimos 5 jogos de cada equipa na ESPN. As estatísticas dão a posse, os passes,
  as bolas longas e os jogadores; os comentários dão os remates em contra-ataque, de bola parada e de cabeça, e as
  faltas no meio-campo adversário. Há ligas sem comentários: o bloco diz então que faltam as transições.
- **Limites**: a altura da pressão e do bloco não é medida (só há indícios), e as ausências vêm dos títulos e resumos
  das notícias, que nem sempre dizem os nomes.
- **Não muda a probabilidade nem a stake**: nos testes com jogos passados, estes padrões não acrescentaram nada ao
  preço da Pinnacle. A inclinação de cada leitura fica em `state/state.json` (`readings`) com esse preço, para medir se
  acerta mais do que ele; só então faria sentido entrar no cálculo.
- **Tempo**: um pedido ao LLM por jogo, 8 em simultâneo (23 jogos: ~5 min). Opções `readings_*` no `config.yaml`.

### CLV: saber cedo se estamos a ganhar à casa
Cada aposta guarda a probabilidade da Pinnacle no momento da aposta. Quando o football-data publica as odds de fecho
(resultado e 2,5 golos), junta-se o CLV: `odd apanhada × probabilidade de fecho − 1`. O football-data deixou de
publicar a Pinnacle a meio de 2025/26; usa-se a Betfair Exchange, tão certeira ao fecho como a Pinnacle (log loss
0,9535 contra 0,9539 em 3 106 jogos com as duas) e grátis. O lucro precisa
de milhares de apostas para deixar de ser sorte; um CLV médio positivo vê-se em dezenas. Aparece no acumulado do
relatório ("CLV +1,2% (12 apostas)").
- **Fecho estragado não conta**: se as probabilidades das odds de fecho não somarem entre 0,99 e 1,08
  (`CLOSING_OVERROUND`), essa fonte é ignorada, e um CLV já guardado com ela é apagado na execução seguinte.
- **Regras antigas à parte**: até 16/12/2026 havia complementos com valor negativo. O CLV dessas apostas aparece
  separado (`RULES_SINCE` em `tracker.py`); só o das regras atuais serve para avaliar a estratégia.

### Odd mínima: apostar logo
As casas portuguesas corrigem as odds na direção da Pinnacle até ao jogo (a Pinnacle quase não se mexe na direção
delas): das apostas com valor na véspera, só 15–35% ainda o têm ao apito, e cerca de 90% do valor apanhado na véspera
fica como CLV (football-data, 2019/20–2025/26). Por isso o relatório sai na véspera, convém apostar logo, e cada aposta
de valor diz a odd mínima a que ainda vale a pena (`(1 + min_edge) / probabilidade`): abaixo dela, o valor acabou.
Uma segunda corrida perto do jogo não compensa os créditos (encontra tão poucas apostas como a da véspera). Cada
aposta guarda a hora em que saiu, para medir o CLV pelas horas que faltavam.

### Boosts (odds aumentadas)
Com margens de 8–11%, quase nenhuma odd normal da Betclic ou da Betano paga mais do que a Pinnacle; um boost pode
pagar (ex.: 1,62 → 2,10). Em cada relatório lê-se a página inicial das duas casas (2 pedidos): os boosts do
resultado final de jogos que ainda não começaram entram como uma cópia do jogo com a odd aumentada e o valor é medido
contra a Pinnacle, como o resto (sem a Pinnacle, um boost não entra). No relatório aparecem como "🚀 Boost da Betclic
(odd normal 1,70) · aposta máxima 10,00 €". Ficam de fora os boosts de outros mercados, as combinadas, os boosts
pessoais (precisam de sessão iniciada) e as Mega Odds da Betano (ofertas para contas novas).

### Lista "alta probabilidade"
À parte das apostas com valor, o relatório traz até 5 apostas com hipótese ≥ 60%, odd ≥ 1,45 e valor esperado positivo
(de jogos sem aposta com valor, a de maior valor esperado de cada jogo), com o "Porquê" e **sem stake**: o valor fica
abaixo do mínimo exigido. Com a margem das casas, a lista fica vazia em muitos dias. À noite aparecem à parte, com o
resultado de 1 € em cada, e não entram nos totais das apostas com valor.

### Ordem do dia: uma só instrução, em % da banca
Cada relatório diz exatamente o que apostar, para o histórico servir de avaliação: as apostas com stake, cada uma
em % da banca com 2 casas (a mesma em todo o relatório), na casa e à odd indicadas ou melhor; tudo o resto (a lista
"alta probabilidade", complementos sem stake) é **não apostar**, e um dia sem apostas diz "não apostar (0% da
banca)". Quando a estratégia do dia reduz uma stake a metade, a lista já mostra a stake reduzida. O que fica em
`state/state.json` é essa instrução: `picks` (cada aposta com a stake, a odd, a probabilidade, o valor, a hora em
que saiu e, depois, o resultado e o CLV) e `plans` (o dia inteiro, também os dias de não apostar). A avaliação
assume que a ordem foi seguida tal e qual.

### O relatório no Telegram
Sai em várias mensagens (1 s entre elas; só a primeira faz som):
1. **Resumo**: a **ordem do dia** («📋 Ordem do dia: 3 apostas · total 1,77% da banca», ou «não apostar (0% da
   banca)»), uma linha por aposta (jogo, hora, seleção, odd, stake em % da banca com 2 casas) e a lista "alta
   probabilidade" (não apostar: só para comparação). Se as casas recusarem a leitura (GitHub) e só se vir o 1X2, diz
   «⚠️ Análise incompleta».
2. **Uma mensagem por aposta**: o essencial em destaque (jogo, aposta, odd, casa, stake, hipótese, odd justa e odd
   mínima, forma) e o **Porquê** detalhado, por secções: 🧠 leitura do jogo (a favor e contra a seleção), 💶 preço, 📊 forma e adversários, padrões do mercado da
   aposta (casa/fora, golos, margem de vitória, primeira parte ou cantos), 🤝 confrontos diretos, 🧩 tática, 🔋
   calendário e cansaço, 📰 notícias e o veredicto. Cada secção tem **uma conclusão a negrito** e 1–3 factos com os
   números que a sustentam. Uma secção só aparece se houver dados para ela; um padrão contra a aposta é dito, não
   escondido; tática, forma e calendário são explicação (já estão no preço da Pinnacle), só as notícias podem mudar
   o veredicto. No fim, a linha 🔎 diz o que foi analisado e o que faltou (escrita pelo código, não pelo LLM).
3. **Alta probabilidade**: os blocos da lista, mais curtos (um facto por secção).
4. **Fim**: a estratégia do dia (ver abaixo), os jogos retirados pelas notícias, o acumulado, os avisos e o aviso
   legal.

O LLM devolve as secções em JSON e o código valida-as (`src/betai/explanation.py`): tópicos sem dados no pedido caem,
e um facto com um número que não está nos dados (percentagem, odd, média, data inventadas) cai também (a conclusão
inventada faz cair a secção; o preço e o veredicto são então escritos pelo código). Os números que a explicação
usa (percentagem que a odd paga, odd justa, odd mínima, contagem da forma) vão já calculados no pedido
(`src/betai/payload.py`, que documenta os blocos do contexto). Todo o texto do LLM é escapado; o negrito é posto pelo
código. Mensagens divididas sem cortar etiquetas e medidas como o Telegram (unidades UTF-16); um 429 espera o
`retry_after` e uma mensagem com HTML recusado segue como texto simples. Se o LLM falhar, a aposta mantém o porquê
numa frase, escrito pelo código.

### Estratégia do dia
No fim do relatório, "🧠 Estratégia do dia" junta **as mesmas apostas e stakes da lista** (de valor e complementos)
e mostra, com a distribuição exata do lucro do dia (jogos independentes): a **probabilidade de terminar o dia com
lucro**, o lucro esperado, o pior e o melhor caso. Nunca contradiz a lista. O plano só pode:
- **reduzir a metade** a stake de apostas de valor, quando isso sobe a probabilidade de acabar o dia com lucro (uma
  vitória passa a cobrir as perdas das outras) e mantém pelo menos 25% do valor esperado (`ev_share`); diz em quais
  e quanto custa. No backtest (2019/20–2023/24, verificado em 2024/25–2025/26): +4 a +7 pontos de dias com lucro
  por 7–11% do lucro esperado, e a probabilidade prevista bate certo com a realizada;
- juntar uma **múltipla** de apostas de valor, só se subir essa probabilidade. Desligado por omissão
  (`strategy.max_legs: 1`): numa múltipla as margens das casas multiplicam-se; a dupla das duas mais prováveis de
  cada dia valeu cerca de −7% do apostado e a tripla −12% contra o fecho, em todas as épocas. A dupla mais provável
  de hoje aparece sempre, com os números dela, para comparar.

Os complementos entram no plano com a sua stake, e a secção diz que o valor deles é positivo mas abaixo do mínimo. Com
`stake.fillers_staked: false` aparecem sem stake (como a lista "alta probabilidade"), ficam fora do plano e dos
totais. Num dia sem apostas com stake, a estratégia é **não apostar** (a aposta opcional, também de valor positivo, só
aparece com `strategy.fun_stake` > 0; desligada desde 15/12/2026, para a ordem do dia ser uma só). O plano fica em
`state/state.json` e à noite é liquidado pelas apostas (uma múltipla só ganha se todas as pernas ganharem): o balanço
mostra o resultado, a probabilidade prevista e o acumulado de 30 dias (dias com lucro contra os previstos).

### Mercados
Lidos na página de cada jogo, nas duas casas: resultado final, hipótese dupla, handicap europeu, golos do jogo, golos de
cada equipa, ambas marcam e resultado ao intervalo; só na Betano, golos na 1.ª parte, resultado + golos e ambas
marcam + golos; só na Betclic, cantos. A hipótese dupla é a soma de dois preços da Pinnacle (exige 2%, como o resultado);
os que saem do ajuste exigem 5% e os combinados 8% (`combo_min_edge`). Medido em 6 000 jogos de 2019/20 a 2025/26
(`scripts/backtest_markets.py`): a previsão e a frequência real diferem em geral menos de 5% (mais em alguns combinados, até 13% a mais). Ficam de fora os marcadores
e o resultado exato: não há preço justo fiável para eles.

O modelo dá a probabilidade de cada resultado exato (matriz de golos); cada mercado soma os resultados em que a
seleção ganha. Ao intervalo usa-se a fração dos golos marcados na 1.ª parte (medida nos dados, à parte para a casa e
para fora). Cada linha de cada mercado tira a sua própria margem; fica a seleção de maior valor do jogo, em todos os
mercados (uma aposta por jogo). Os cantos têm regras próprias (ver «Cantos»).

Verificação com os jogos desta época (`scripts/check_markets.py`): handicap e intervalo bem calibrados (1–2 pontos);
nos golos o modelo é um pouco pior do que o mercado. A Betclic cobra margens muito maiores fora do 1X2 (≈10% no 1X2,
14% nos golos e ambas marcam, 17% no handicap, 19% no intervalo, a 12/12/2026), por isso a maior parte das
apostas com valor continua a vir do 1X2.

### Cantos
**O que entra.** Da Betclic: total de cantos (~5 linhas), cantos de cada equipa, "mais cantos" e handicap de cantos
(meias-linhas). Não vêm no HTML da página do jogo: chegam por um pedido gRPC-web por jogo (separador "Estatísticas",
sem sessão; `src/betai/grpcweb.py`, `src/betai/corner_markets.py`), no máximo um por jogo em cada execução e com
2,5 s entre pedidos (~1–2 min a mais num dia cheio). Jogos a mais de ~4 dias ainda não têm cantos. Ficam de fora
os cantos da Betano (margem ~25%; no total de cantos, pior preço do que a Betclic em 189 de 192 lados
comparados), os da 1.ª parte (o football-data só tem os do jogo inteiro: não há como os prever nem liquidar) e os
boosts de cantos (para depois).

**Modelo de cantos** (`src/betai/corner_model.py`): os cantos esperados de cada equipa partem do preço justo do jogo
(o favorito ganha mais cantos; mais golos esperados, mais cantos) e de um rácio de cantos ganhos/concedidos por
equipa (meia-vida de 180 dias, puxado para a média com uma priori de 200 cantos); o total segue uma binomial negativa
e a divisão casa/fora uma beta-binomial. Nas épocas de teste (2024/25–2026/27, 4 888 jogos) está bem calibrado e é
melhor do que as frequências da liga em todos os mercados, mas erra vários pontos percentuais.

**Limites honestos.** As margens dos cantos são enormes: ~18% na Betclic (16–25% nas casas medidas), contra ~10% no
1X2. Com elas, o nosso modelo sozinho não encontra valor que os dados confirmem. Por isso:
- **valor só contra a Pinnacle**: uma aposta de cantos só existe com o preço de cantos da Pinnacle sem margem para a
  mesma linha (`odd × probabilidade da Pinnacle − 1 ≥ 3%`, `corners_min_edge`, e ≤ 15%, `derived_max_edge`). Sem esse
  preço, os cantos são só informação: nunca são aposta de valor, de complemento nem da lista "alta probabilidade";
- espera **poucas apostas de cantos** (muitos dias, nenhuma): numa linha 50/50 a 1,70, 3% de valor exige que a
  Pinnacle dê ≥ 61%, ou seja, que a Betclic se engane em ~10 pontos;
- o "mais cantos" (1X2 de cantos) não tem preço na Pinnacle: nunca é aposta.

**Orçamento da The Odds API.** O preço de cantos da Pinnacle vem do pedido de um jogo (`alternate_totals_corners`;
1 crédito por mercado e por jogo). Em cada execução, depois de ler todas as ligas, escolhem-se os
`corners_reference_games` (3) jogos de maior **valor aparente** (odd da Betclic × probabilidade do nosso modelo − 1,
nas linhas que a Pinnacle pode dar) com valor aparente ≥ `corners_screen_edge` (0%); nunca se pede com menos de
`odds_api_low_credits` (60) créditos. Até 3 créditos por relatório: ~90 por mês com um relatório por dia, mais os ~200
do resultado e dos golos, ~290 dos 500 do plano grátis. Cada mercado a mais em `corners_reference_markets` (cantos de
cada equipa, `alternate_team_totals_corners`; handicap, `alternate_spreads_corners`) custa mais 1 crédito por jogo:
com os três, ~270 por mês só nos cantos, o que já não cabe no plano grátis. As respostas ficam 15 min
em `state/odds_cache.json`.

**Liquidação.** No balanço da noite, pelos cantos do placar da ESPN ("wonCorners"); se o placar não os tiver, a
aposta fica ⏳ até o football-data os publicar (colunas HC/AC, 2 a 3 vezes por semana; liquidada no relatório
seguinte, conta nos totais mas não aparece no balanço de um dia). No GitHub não há apostas de cantos novas (a Betclic
recusa os servidores do GitHub). O `--dry-run` não pede os cantos da Pinnacle (não gasta créditos): aí os cantos
são só informação.

**Para a explicação.** Cada jogo analisado leva `context["corners"]`: cantos esperados (casa, fora, total), a linha
principal de cada mercado com a odd justa (da Pinnacle se houver, senão do modelo), a odd da Betclic e a margem, a
fonte (`pinnacle` ou `corners_model`) e uma frase pronta (`label`).

### Correr à mão
O GitHub envia o relatório das próximas 24 h de manhã (só 1X2, pela The Odds API); à mão no computador há os
mercados da página de cada jogo:
`PYTHONPATH=src .venv/bin/python -m betai.main --day tomorrow` analisa os jogos de amanhã e envia para o bot
(`--dry-run` só mostra; `--morning` faz o das próximas 24 h). Os mercados da página de cada jogo só se leem fora do GitHub (a Betclic recusa os
servidores do GitHub; lá só há o 1X2 da The Odds API). Um jogo já sugerido não volta a entrar, e as apostas já
sugeridas para o dia contam para o mínimo (3), o máximo (10) e a exposição do dia.

### Nível dos adversários
A forma ("🟢🟢🟡") não diz contra quem foi. Cada equipa é classificada pela força que o modelo lhe dá (ataque ÷
defesa, já ajustada ao calendário) em três níveis iguais (forte, médio, fraco), e cada um dos últimos 6 jogos é
comparado com os pontos que o modelo esperaria (3 × P(vitória) + P(empate)). O relatório mostra "🆚 Contra quem" e o
LLM pesa a forma pelo nível dos adversários. As probabilidades já contam com isto (o modelo ajusta a força de cada
equipa pela dos adversários); aqui serve para explicar e para a análise.

### Táticas
Cada execução recolhe, no placar da ESPN, a formação inicial das duas equipas de cada jogo terminado (época atual e
anterior; `state/formations.json`, até `formations_budget` jogos por execução) e, sem pedidos a mais, a posse, os
cantos, os passes e as bolas longas. O relatório mostra o perfil de cada equipa e, no máximo, uma frase:

```
🧩 Tática: Liverpool 4-2-3-1 (domina a posse) · Leeds 3-4-2-1
      Liverpool fez 1,5 pts/jogo contra defesas a 3/5 (esperado 2,2), 15 jogos — amostra pequena, não muda a probabilidade
```

O perfil é a formação habitual (a mais usada nos últimos 5 jogos: às 9 h ainda não há onzes), a linha defensiva
(a 3/5 ou a 4), as pontas de lança, a posse média dos últimos 10 jogos (≥ 55% domina a posse, ≤ 45% bloco baixo) e o
jogo direto ou a construção curta (bolas longas por passe). O registo compara os pontos de uma equipa contra um perfil
"distintivo" (defesas a 3/5, 2 pontas de lança, posse dominante, bloco baixo, jogo direto, construção curta) com os
que o preço de fecho esperava nesses jogos (últimos 730 dias, pelo menos 8 jogos e uma diferença de 0,5 pts/jogo), com
uma etiqueta: "amostra pequena" (menos de 20 jogos), "indício fraco" ou "sem efeito comprovado".

**Testado, não prevê**: com 15 374 jogos das 6 ligas (2019/20 a 2026/27) e 79 hipóteses (equipa × perfil e estilo ×
estilo), escolhidas nas épocas antigas e verificadas nas recentes, nenhuma se repetiu fora da amostra. Nos 1 629 casos
em que o relatório mostraria um registo (diferença aparente média de 0,65 pts/jogo), o jogo seguinte ficou a −0,01 ±
0,06 pts do esperado. Frases como "esta equipa tem dificuldade contra defesas a 5" descrevem o passado, não o
próximo jogo: por isso não entram nas probabilidades, no valor, na stake nem na decisão do LLM (que só as pode citar
tal e qual). Os jogos guardados antes disto recebem as estatísticas aos poucos (`espn_backfill_budget`, 300 pedidos
extra por execução, com 0,3 s entre pedidos: ~100 placares e os resumos dos últimos 120 dias; depois, nenhum).

### Jogos a meio da semana
Quando o último jogo de uma equipa foi na Europa ou numa taça há 4,5 dias ou menos, o relatório diz onde e quando foi
e quantos dos 11 habituais na liga (os com mais minutos nos últimos 5 jogos da liga) jogaram 60 minutos ou mais e o
jogo todo:

```
🔋 Sporting CP jogou na quarta em casa (Liga dos Campeões), há 4 dias: 10 dos 11 habituais jogaram 60 min ou mais (7 o jogo todo). Carga alta dos habituais: alguma rotação no onze é possível (o onze só sai 1 h antes).
      O preço já tem em conta este calendário: é contexto, não muda a probabilidade.
```

As folhas de jogo (minutos de cada jogador) dos jogos da liga vêm dos resumos que a recolha das formações já pede;
as dos jogos europeus e de taça, de 16 a 32 placares e 0 a ~20 resumos da ESPN por relatório. Ficam 70 dias em
`state/fatigue_sheets.json`.

**Testado, já está no preço**: em 1 408 jogos de liga a seguir a um jogo europeu ou de taça (2023/24 a 2026/27,
treino e teste separados), a carga dos habituais não previu pontos, golos nem cantos para lá das odds da Pinnacle (nem
as de abertura, que o bot vê na véspera, nem as de fecho). A rotação no jogo seguinte também não é previsível (erro
médio de ~1,3 jogadores): o bot nunca diz quantos jogadores vão descansar nem que uma equipa "vai estar cansada".
É só contexto, no máximo uma oração na explicação do LLM; só notícias de rotação ou ausências mudam a decisão. A Taça
da Liga portuguesa não está na ESPN e fica de fora.

### Stake
Kelly completa: `f = (p × odd − 1) / (odd − 1)`. Usa-se 1/4 (as probabilidades são estimativas e a Kelly completa
arrisca demais quando estão erradas), com mínimo 0,5% (`filler_stake`), máximo 3% por aposta e 10% no total do dia (as stakes são
reduzidas na mesma proporção). Com `bankroll_eur` no `config.yaml`, o relatório mostra também os euros.

### Performance do fim do dia
A partir das 23:30 de Lisboa (`evening_report_time`), a primeira execução liquida as apostas dos jogos jogados
nesse dia (sugeridas no relatório desse dia ou num anterior, já que a manhã olha para as 24 h seguintes) com o placar
público da ESPN (resultado minutos depois do fim, sem chave) e envia a performance: cada aposta (✅/❌/⏳, resultado,
lucro em % e €), o total do dia (separando as de valor das de complemento 🔸), o resultado da estratégia do dia
contra o previsto, os últimos 30 dias, o total e um comentário curto do LLM. Jogos ainda sem resultado ficam ⏳ e são liquidados na execução seguinte.

### Histórico
Cada aposta sugerida fica em `state/state.json` e é liquidada pelo placar da ESPN ou, em último caso, quando o
resultado aparece no football-data (que atualiza 2 a 3 vezes por semana). O relatório mostra os últimos 30 dias e o total: ganhas, resultado e ROI.
**É este número que diz se o modelo funciona**: dá-lhe algumas centenas de apostas antes de confiar nele.

## Fontes e limites
- **Betclic**: odds 1X2 lidas da página de cada competição. Os outros mercados (golos, ambas marcam) só carregam no
  browser, por isso ainda não entram. **Nos servidores do GitHub a Betclic recusa a leitura (403)**: aí as odds vêm
  da [The Odds API](https://the-odds-api.com) (`ODDS_API_KEY`), que tem a **Betclic França** (`betclic_fr`) —
  odds próximas das da Betclic Portugal, mas não iguais. O plano grátis dá 500 créditos/mês.
- **Pinnacle** (preço justo): pela The Odds API, 2 créditos por liga com jogos em cada relatório (resultado e
  golos): até 12 por relatório com 6 ligas, ~200 por mês com um relatório por dia; mais até 3 dos cantos (ver
  «Cantos»). Cada resposta fica guardada 15 min (com 2 h, um preço velho da Pinnacle criou valor falso a 17/12/2026)
  em `state/odds_cache.json` (repetir o relatório logo a seguir não gasta), e o relatório avisa quando restam menos
  de 60 créditos (`odds_api_low_credits`). As corridas automáticas do GitHub não gastam créditos (só o balanço da
  noite).
- **Apostas de complemento**: com menos de `min_picks` apostas de valor, entram as melhores das restantes que tenham
  valor esperado positivo (abaixo do mínimo exigido). Se não houver, o dia fica com menos apostas ou nenhuma. Passam
  pela mesma análise de notícias, vêm marcadas com 🔸 e levam uma stake fixa pequena (`filler_stake`). Contam no
  histórico como as outras, à parte nos totais (com valor / complementos), para avaliar o custo. Com `fillers_staked:
  false` aparecem sem stake e ficam fora dos totais e da estratégia do dia.
- **Betano**: odds 1X2 lidas da página de cada liga e os outros mercados da página de cada jogo (`betano_path` no `config.yaml`; as páginas de desporto estão
  abertas no robots.txt). Se o site recusar a leitura (ex.: nos servidores do GitHub), fica de fora nesse dia, sem
  contornar a recusa. Os dados vêm embutidos na página ou do endereço `/api/` que ela indica (`betano_state.py`).
  Se o número de uma liga mudar no site (as competições europeias passaram de `434` a `434g`), o endereço novo é
  procurado pelo nome na lista de competições e o registo avisa para atualizar o `config.yaml`.
- Ligas: as 6 principais, 5 médias ou segundas divisões (Eredivisie, 2. Bundesliga, Serie B, Süper Lig e Grécia) e,
  desde 17/12/2026, Championship, League One e LaLiga 2 (`leagues` no `config.yaml`). Para outra liga é preciso o
  código do football-data e o número da competição na Betclic; sem `betclic_id` (League One), só conta a Betano.
- Os nomes das equipas da Betclic ("Sporting CP", "Nápoles") são ligados aos do football-data ("Sp Lisbon",
  "Napoli") por semelhança e, nos difíceis, pelo LLM (só entre as equipas da mesma liga); ficam guardados no estado.
- Equipas recém-promovidas têm poucos dados: o modelo puxa-as para a média da liga.
- **Números dos estudos**: os resultados citados em «Estratégia do dia», «Cantos», «Táticas» e «Jogos a meio da
  semana» vêm de estudos pontuais feitos em dezembro de 2026 com os dados do football-data e da ESPN. Os scripts
  desses estudos não estão no repositório (só os backtests de `scripts/`) e o bot não os recalcula: valem como
  ordem de grandeza e devem ser refeitos se as regras mudarem.
- Taças e competições europeias não estão incluídas no modelo (o football-data só tem campeonatos); só entram como
  contexto («Jogos a meio da semana»).

## Configuração (como o U23 Scout: GitHub Actions acordado pelo cron-job.org)

### 1. Bot do Telegram (novo, só para as apostas)
1. No Telegram, fala com **@BotFather** → `/newbot` → guarda o **token**.
2. Manda uma mensagem qualquer ao bot novo.
3. Abre `https://api.telegram.org/bot<TOKEN>/getUpdates` no browser e copia o `"chat":{"id": ...}` → **chat id**.

### 2. Repositório no GitHub
1. Cria um repositório **privado** e vazio (sem README nem .gitignore) e envia esta pasta.
2. *Settings → Secrets and variables → Actions → New repository secret*:
   `TELEGRAM_BOT_TOKEN` e `TELEGRAM_CHAT_ID` (do bot novo), `LLM_API_KEY` (a mesma do U23 Scout),
   `ODDS_API_KEY` (conta grátis em the-odds-api.com) e, se o U23 Scout tiver, `LLM_BASE_URL`.
3. *Settings → Actions → General → Workflow permissions*: **Read and write** (o workflow grava o estado).

### 3. Acordar o GitHub (cron-job.org)
O `schedule` do GitHub atrasa ou salta corridas, por isso fica só como rede de segurança (22:40 e 23:40 UTC). No
GitHub sai o relatório das apostas na primeira execução a partir das 09:00 (`report_hour`; ~3 créditos da The Odds
API por liga com jogos) e a performance da noite na primeira a partir das 23:30 (`evening_report_time`). O
`--no-morning` desliga o relatório automático (volta a ser só à mão, ver «Correr à mão»). Para pedir um relatório
já: *Actions → Run workflow* com `mode` morning ou tomorrow. Bastam **duas** execuções por dia (09:10 e 23:35). Se a da noite falhar ou atrasar, a primeira
execução seguinte fora da hora da noite (a do cron de manhã ou o `--day tomorrow` à mão) envia o balanço de ontem
em atraso, uma vez.

1. **Token do GitHub** (só para este repositório): *Settings (do perfil) → Developer settings →
   Personal access tokens → Fine-grained tokens → Generate new token* → *Only select repositories* → este
   repositório → *Permissions → Actions*: **Read and write**.
2. Em [cron-job.org](https://cron-job.org), *Create cronjob*:
   - **URL**: `https://api.github.com/repos/<utilizador>/<repositório>/actions/workflows/daily.yml/dispatches`
   - **Execution schedule**: todos os dias às **23:35** (fuso Europe/Lisbon)
   - *Advanced* → **Request method** `POST`; **Headers** `Authorization: Bearer <token>`,
     `Accept: application/vnd.github+json`, `X-GitHub-Api-Version: 2022-11-28`; **Request body** `{"ref":"main"}`
3. *Test run*: resposta **204** e uma corrida nova em *Actions*. 401/403 = token; 404 = URL ou repositório.

A Betclic recusa pedidos vindos dos servidores do GitHub: sem `ODDS_API_KEY` o relatório diz "Não foi possível
obter odds".

## Correr localmente
```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
cp .env.example .env   # preenche (o bot novo do Telegram e a chave do LLM)
cd src
../.venv/bin/python -m betai.main --test-telegram   # mensagem de teste
../.venv/bin/python -m betai.main --dry-run         # relatório na consola; não envia nem grava
../.venv/bin/python -m betai.main --morning         # envia já o relatório da manhã
../.venv/bin/python -m betai.main --evening         # envia já a performance do dia
cd .. && .venv/bin/pytest && .venv/bin/ruff check src tests
```
Ajusta `bankroll_eur`, as ligas e as regras de stake no `config.yaml`.

## Aviso
As probabilidades são estimativas e as apostas têm valor esperado positivo só se o modelo estiver certo — o que o
histórico vai mostrar. Aposta só o que podes perder e, se o jogo deixar de ser diversão, procura ajuda.
