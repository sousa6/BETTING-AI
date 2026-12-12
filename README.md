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
  → preço justo: odds da Pinnacle sem margem (resultado e linha de golos, pela The Odds API)
  → valor: probabilidade da Pinnacle × melhor odd − 1 ≥ 2% (3 a 10 apostas por dia, as de maior valor)
  → as 13 melhores candidatas: notícias do jogo (Bing News) + análise do LLM (confirma, reduz ou retira)
  → stake: 1/4 de Kelly, máx. 3% por aposta e 10% por dia
  → mínimo de 3 apostas por dia: se faltarem, completa com as melhores sem valor ("complemento", 0,5% da banca)
  → relatório no Telegram (uma vez por dia) + registo das apostas para medir o resultado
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

### CLV: saber cedo se estamos a ganhar à casa
Cada aposta guarda a probabilidade da Pinnacle no momento da aposta. Quando o football-data publica as odds de fecho
(resultado e 2,5 golos), junta-se o CLV: `odd apanhada × probabilidade de fecho − 1`. O football-data deixou de
publicar a Pinnacle a meio de 2025/26; usa-se a Betfair Exchange, tão certeira ao fecho como a Pinnacle (log loss
0,9535 contra 0,9539 em 3 106 jogos com as duas) e grátis. O lucro precisa
de milhares de apostas para deixar de ser sorte; um CLV médio positivo vê-se em dezenas. Aparece no acumulado do
relatório ("CLV +1,2%").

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
À parte das apostas com valor, o relatório traz até 5 apostas com hipótese ≥ 60% e odd ≥ 1,45 (de jogos sem aposta
com valor, a de maior valor esperado de cada jogo), com o "Porquê" e o valor esperado à vista, **sem stake**: a
margem da casa faz com que quase todas tenham valor esperado negativo (ganham mais vezes, mas perdem dinheiro a longo
prazo). À noite aparecem à parte, com o resultado de 1 € em cada, e não entram nos totais das apostas com valor.

### Mercados
O modelo dá a probabilidade de cada resultado exato (matriz de golos); cada mercado soma os resultados em que a
seleção ganha. Ao intervalo usa-se a fração dos golos marcados na 1.ª parte (medida nos dados, à parte para a casa e
para fora). Cada linha de cada mercado tira a sua própria margem; fica a seleção de maior valor do jogo, em todos os
mercados (uma aposta por jogo). Os cantos ficam de fora: a Betclic só os mostra depois de a página abrir no browser.

Verificação com os jogos desta época (`scripts/check_markets.py`): handicap e intervalo bem calibrados (1–2 pontos);
nos golos o modelo é um pouco pior do que o mercado. A Betclic cobra margens muito maiores fora do 1X2 (≈10% no 1X2,
14% nos golos e ambas marcam, 17% no handicap, 19% no intervalo, a 12/12/2026), por isso a maior parte das
apostas com valor continua a vir do 1X2.

### Correr à mão
O relatório das apostas corre à mão no computador (no GitHub só sai o balanço da noite):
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
lucro em % e €), o total do dia (separando as de valor das de complemento 🔸), os últimos 30 dias, o total e um
comentário curto do LLM. Jogos ainda sem resultado ficam ⏳ e são liquidados na execução seguinte.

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
  golos): até 12 por relatório com 6 ligas, ~200 por mês com um relatório por dia. Cada resposta fica guardada 2 h
  em `state/odds_cache.json` (repetir o relatório logo a seguir não gasta), e o relatório avisa quando restam menos
  de 60 créditos (`odds_api_low_credits`). As corridas automáticas do GitHub não gastam créditos (só o balanço da
  noite).
- **Apostas de complemento**: para cumprir o mínimo diário (`min_picks`), entram as melhores das restantes, mesmo
  sem valor esperado positivo. Passam pela mesma análise de notícias, vêm marcadas com 🔸 e levam uma stake fixa
  pequena (`filler_stake`). Contam no histórico como as outras.
- **Betano**: odds 1X2 lidas da página de cada liga (`betano_path` no `config.yaml`; as páginas de desporto estão
  abertas no robots.txt). Se o site recusar a leitura (ex.: nos servidores do GitHub), fica de fora nesse dia, sem
  contornar a recusa. Os outros mercados da Betano ainda não entram.
- Ligas: Liga Portugal, Premier League, La Liga, Serie A, Bundesliga e Ligue 1 (`leagues` no `config.yaml`).
  Para outra liga é preciso o código do football-data e o número da competição na Betclic.
- Os nomes das equipas da Betclic ("Sporting CP", "Nápoles") são ligados aos do football-data ("Sp Lisbon",
  "Napoli") por semelhança e, nos difíceis, pelo LLM (só entre as equipas da mesma liga); ficam guardados no estado.
- Equipas recém-promovidas têm poucos dados: o modelo puxa-as para a média da liga.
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
GitHub só sai a performance da noite, na primeira execução a partir das 23:30 (`evening_report_time`); o relatório
das apostas corre à mão no computador (ver «Correr à mão»), e as execuções automáticas de manhã terminam logo
(`--no-morning`), sem gastar créditos. Para pedir o relatório no GitHub na mesma: *Actions → Run workflow* com
`mode` morning ou tomorrow. Basta **uma** execução por dia (23:35).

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
