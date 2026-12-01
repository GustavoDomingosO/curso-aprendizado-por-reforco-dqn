"""
Ablacao do DQN: o replay buffer e a rede-alvo importam mesmo?

Quatro variantes, mesma rede, mesmos hiperparametros, as mesmas sementes:

    completo        replay sim · rede-alvo sim
    sem-replay      replay nao · rede-alvo sim
    sem-alvo        replay sim · rede-alvo nao
    nenhuma         replay nao · rede-alvo nao  (Q-learning com uma rede no lugar da tabela)

Mede (1) o retorno da politica gulosa ao longo do treino e (2) a media de
max_a q(S, a, w) nos lotes de treino. A segunda e o diagnostico do mecanismo:
no CartPole-v1 (R' = 1 por passo, gamma = 0.99) o valor verdadeiro de um estado
nunca passa de (1 - gamma^500) / (1 - gamma) ~ 99.3, entao uma estimativa muito
acima disso e superestimacao.

As execucoes sao independentes e rodam em paralelo, uma por processo.

Requer numpy, torch, gymnasium e matplotlib.

Usar:
    python experimento_ablacao.py
    python experimento_ablacao.py --sementes 3 --passos 20000
    python experimento_ablacao.py --so-figura        # reaproveita resultados/ ja salvos
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import dqn

VARIANTES = {
    "completo": dict(replay=True, alvo=True),
    "sem-replay": dict(replay=False, alvo=True),
    "sem-alvo": dict(replay=True, alvo=False),
    "nenhuma": dict(replay=False, alvo=False),
}
ROTULOS = {
    "completo": "completo (replay + rede-alvo)",
    "sem-replay": "sem replay",
    "sem-alvo": "sem rede-alvo",
    "nenhuma": "sem nenhum dos dois",
}
CORES = {"completo": "#1b7837", "sem-replay": "#e08214", "sem-alvo": "#2166ac", "nenhuma": "#b2182b"}

AQUI = os.path.dirname(os.path.abspath(__file__))
RESULTADOS = os.path.join(AQUI, "resultados")
MEDIA = os.path.join(AQUI, "..", "media")


def rodar(tarefa):
    variante, semente, passos = tarefa
    log = dqn.treinar(passos=passos, semente=semente, **VARIANTES[variante])
    with open(os.path.join(RESULTADOS, f"{variante}_s{semente}.json"), "w") as f:
        json.dump(log, f)
    return variante, semente, float(np.mean(log["retorno_aval"][-10:]))


def carregar(sementes):
    dados = {}
    for v in VARIANTES:
        dados[v] = []
        for s in range(sementes):
            with open(os.path.join(RESULTADOS, f"{v}_s{s}.json")) as f:
                dados[v].append(json.load(f))
    return dados


def faixa(ax, x, ys, cor, rotulo):
    ys = np.array(ys)
    ax.plot(x, ys.mean(axis=0), color=cor, lw=1.6, label=rotulo)
    ax.fill_between(x, ys.min(axis=0), ys.max(axis=0), color=cor, alpha=0.15, lw=0)


def figuras(dados, aleatoria, gamma, sementes):
    import matplotlib.pyplot as plt

    # (1) retorno da politica gulosa
    fig, ax = plt.subplots(figsize=(9, 5))
    for v, logs in dados.items():
        faixa(ax, logs[0]["passo_aval"], [l["retorno_aval"] for l in logs], CORES[v], ROTULOS[v])
    ax.axhline(aleatoria, color="gray", ls="--", lw=1, label=f"politica aleatoria ({aleatoria:.0f})")
    ax.axhline(500, color="gray", ls=":", lw=1)
    ax.set_xlabel("passos de interacao")
    ax.set_ylabel("retorno da politica gulosa")
    ax.set_ylim(0, 520)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"CartPole-v1 — ablacao do DQN (media e faixa min-max de {sementes} sementes)")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "ablacao_retorno.png"), dpi=150)

    # (2) diagnostico: max_a q
    fig, ax = plt.subplots(figsize=(9, 5))
    for v, logs in dados.items():
        faixa(ax, logs[0]["passo_q"], [l["q_max"] for l in logs], CORES[v], ROTULOS[v])
    teto = (1 - gamma ** 500) / (1 - gamma)
    ax.axhline(teto, color="gray", ls="--", lw=1, label=f"valor verdadeiro maximo ({teto:.0f})")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel("passos de interacao")
    ax.set_ylabel("media de max_a q(S, a, w) no lote (escala symlog)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("O que a rede acha que os estados valem")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "ablacao_qmax.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sementes", type=int, default=5)
    ap.add_argument("--passos", type=int, default=30000)
    ap.add_argument("--processos", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--so-figura", action="store_true")
    args = ap.parse_args()

    os.makedirs(RESULTADOS, exist_ok=True)
    os.makedirs(MEDIA, exist_ok=True)

    if not args.so_figura:
        tarefas = [(v, s, args.passos) for v in VARIANTES for s in range(args.sementes)]
        print(f"{len(tarefas)} execucoes ({len(VARIANTES)} variantes x {args.sementes} sementes), "
              f"{args.passos} passos, {args.processos} processos")
        with ProcessPoolExecutor(args.processos) as ex:
            for variante, semente, final in ex.map(rodar, tarefas):
                print(f"  {variante:<11} semente {semente}: retorno guloso final {final:6.1f}")

    dados = carregar(args.sementes)
    aleatoria = float(np.mean([dqn.aleatoria("CartPole-v1", 100, s) for s in range(args.sementes)]))

    print(f"\n{'variante':<12} {'final (media ± dp)':>20} {'melhor ponto':>14} {'max q final':>13}")
    print("-" * 62)
    for v, logs in dados.items():
        finais = [np.mean(l["retorno_aval"][-10:]) for l in logs]
        melhores = [max(l["retorno_aval"]) for l in logs]
        qs = [np.mean(l["q_max"][-10:]) for l in logs]
        print(f"{v:<12} {np.mean(finais):>12.1f} ± {np.std(finais):<5.1f} {np.mean(melhores):>14.1f} {np.mean(qs):>13.1f}")
    print(f"{'aleatoria':<12} {aleatoria:>12.1f}")

    figuras(dados, aleatoria, 0.99, args.sementes)
    print("\nfiguras salvas em ../media/ (ablacao_retorno.png, ablacao_qmax.png)")


if __name__ == "__main__":
    main()
