# Betting-AI

Análise diária de apostas de futebol (resultado 1X2) que envia para o **Telegram** as apostas com valor e a
**stake** (percentagem da banca) de cada uma. Usa o mesmo modelo LLM e o mesmo bot do Telegram do U23 Scout.

## O que faz, todos os dias

```
Resultados das ligas (football-data.co.uk: golos + xG, época atual e anterior)
  → modelo de golos (Poisson + Dixon-Coles, jogos recentes pesam mais) → probabilidades 1X2
  → padrões: tabela, forma (últimos 6), casa/fora, golos por jogo, +2,5 golos, ambas marcam, confrontos diretos
  → odds da Betclic dos jogos das próximas 24 h
  → valor: probabilidade (50% modelo + 50% mercado) × odd − 1 ≥ 4%
  → as 8 melhores candidatas: notícias do jogo (Bing News) + análise do LLM (confirma, reduz ou retira)
  → stake: 1/4 de Kelly, máx. 3% por aposta e 10% por dia
  → relatório no Telegram (uma vez por dia) + registo das apostas para medir o resultado
```

### Porque a probabilidade mistura modelo e mercado
O modelo só vê resultados; o mercado já reflete lesões, onzes e notícias. Apostar sempre que o modelo discorda
do mercado seria apostar muitas vezes contra informação que o modelo não tem. Por isso:
- a probabilidade final é a média das duas (`model_weight: 0.5`);
- discordâncias acima de 15 pontos são ignoradas (sinal de que falta informação ao modelo);
- o LLM lê as notícias e só pode **manter**, **reduzir a metade** ou **retirar** uma aposta, nunca aumentar.

### Stake
Kelly completa: `f = (p × odd − 1) / (odd − 1)`. Usa-se 1/4 (as probabilidades são estimativas e a Kelly completa
arrisca demais quando estão erradas), com mínimo 0,5%, máximo 3% por aposta e 10% no total do dia (as stakes são
reduzidas na mesma proporção). Com `bankroll_eur` no `config.yaml`, o relatório mostra também os euros.

### Histórico
Cada aposta sugerida fica em `state/state.json` e é liquidada quando o resultado aparece nos dados (o football-data
atualiza 2 a 3 vezes por semana). O relatório mostra os últimos 30 dias e o total: ganhas, resultado e ROI.
**É este número que diz se o modelo funciona**: dá-lhe algumas centenas de apostas antes de confiar nele.

## Fontes e limites
- **Betclic**: odds 1X2 lidas da página de cada competição. Os outros mercados (golos, ambas marcam) só carregam no
  browser, por isso ainda não entram.
- **Betano**: o site recusa leituras automáticas (HTTP 403, proteção anti-robôs) e isso não é contornado. Fica de
  fora até haver uma forma permitida (ex.: uma API de odds paga).
- Ligas: Liga Portugal, Premier League, La Liga, Serie A, Bundesliga e Ligue 1 (`leagues` no `config.yaml`).
  Para outra liga é preciso o código do football-data e o número da competição na Betclic.
- Os nomes das equipas da Betclic ("Sporting CP", "Nápoles") são ligados aos do football-data ("Sp Lisbon",
  "Napoli") por semelhança e, nos difíceis, pelo LLM (só entre as equipas da mesma liga); ficam guardados no estado.
- Equipas recém-promovidas têm poucos dados: o modelo puxa-as para a média da liga.
- Taças e competições europeias não estão incluídas (o football-data só tem campeonatos).

## Configuração
1. `python3.11 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt`
2. `.env` com `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `LLM_API_KEY` (e `LLM_BASE_URL` se aplicável); ver
   `.env.example`. Já foi copiado do U23 Scout.
3. Ajusta `bankroll_eur`, as ligas e as regras de stake no `config.yaml`.

## Correr
```bash
cd src
../.venv/bin/python -m betai.main --test-telegram   # mensagem de teste
../.venv/bin/python -m betai.main --dry-run         # relatório na consola; não envia nem grava
../.venv/bin/python -m betai.main                   # análise do dia → Telegram (uma vez por dia)
../.venv/bin/python -m betai.main --force           # envia de novo hoje
cd .. && .venv/bin/pytest && .venv/bin/ruff check src tests
```

### Agendamento (escolhe um)
- **Neste computador** (systemd, todos os dias às 09:00; corre ao ligar se o computador estava desligado):
  ```bash
  mkdir -p ~/.config/systemd/user && cp deploy/betting-ai.* ~/.config/systemd/user/
  systemctl --user daemon-reload && systemctl --user enable --now betting-ai.timer
  ```
- **GitHub Actions**: repositório privado com os segredos `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `LLM_API_KEY`
  (e `LLM_BASE_URL`); o workflow `.github/workflows/daily.yml` corre às 08:00 UTC e grava o estado no repositório.
  A Betclic pode recusar pedidos vindos dos servidores do GitHub: confirma no log da primeira corrida.

## Aviso
As probabilidades são estimativas e as apostas têm valor esperado positivo só se o modelo estiver certo — o que o
histórico vai mostrar. Aposta só o que podes perder e, se o jogo deixar de ser diversão, procura ajuda.
