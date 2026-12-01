# Scripts — DQN: _replay buffer_ e rede-alvo

Três scripts. Todos rodam em CPU. Ambiente: Python 3.12 (as versões fixadas de `torch` e `numpy` não têm _wheel_ para o 3.13+).

```bash
cd 05-dqn
python -m venv .venv
.venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd scripts
```

| Script | Para quê | Tempo (CPU) |
|---|---|---|
| [`dqn.py`](./dqn.py) | o DQN do zero; treina uma execução | ~1 min |
| [`experimento_ablacao.py`](./experimento_ablacao.py) | a ablação 2×2 do README (figuras 1 e 2) | ~3 min (20 execuções, 10 processos) |
| [`varredura_C.py`](./varredura_C.py) | varredura do período de cópia $C$ (figura 3) | ~4 min (30 execuções, 10 processos) |

## 1. Uma execução do DQN

```bash
python dqn.py                       # 30000 passos, DQN completo
python dqn.py --rapido              # 10000 passos
python dqn.py --sem-replay          # lote = as 64 últimas transições
python dqn.py --sem-alvo            # w- = w sempre
python dqn.py --sem-replay --sem-alvo --semente 3
```

**O que esperar** (`--semente 0`, valores padrão, 30000 passos): o retorno da política gulosa sobe de ~20 (política aleatória: ~22) para a faixa de 100 a 500 em poucos milhares de passos e oscila, porque o DQN é instável mesmo no CartPole. A coluna `max q` cresce de ~0 até perto de 100, o valor verdadeiro máximo (veja o README principal). Os números mudam entre sementes e entre versões do `torch`: o que deve se repetir é a forma, não o valor.

## 2. A ablação

```bash
python experimento_ablacao.py                  # roda 4 variantes x 5 sementes e gera as figuras
python experimento_ablacao.py --so-figura      # refaz as figuras a partir de resultados/
python experimento_ablacao.py --sementes 3 --passos 20000    # versão reduzida
```

Salva um `.json` por execução em `resultados/` e as figuras `ablacao_retorno.png` e `ablacao_qmax.png` em `../media/`.

**O que esperar:**
- Na figura de retorno, a variante completa termina no alto (retorno final médio em torno de 400), a "sem nenhum dos dois" no baixo (~150), e as faixas das sementes **se sobrepõem bastante**. Com 5 sementes, a ordem entre as variantes intermediárias não é confiável.
- Na figura de $\max_a q$, as variantes com rede-alvo ficam abaixo de 100, e a **sem rede-alvo** passa de 1000 e sobe até ~$10^4$ ou mais. Esse sinal aparece em todas as sementes.

## 3. Varredura de $C$

```bash
python varredura_C.py
python varredura_C.py --C 25 50 100 200 --sementes 5
```

**O que esperar:** curva em U invertido: $C$ muito pequeno e muito grande rendem retorno menor, com o ponto alto entre 50 e 100 (cerca de 400 a 450). A varredura usa sementes a partir de 100, distintas das da ablação.
