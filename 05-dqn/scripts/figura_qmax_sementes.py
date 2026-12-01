"""
max_a q(S, a, w) por semente, uma variante por painel.

A figura 2 do experimento mostra a media das sementes, e a media esconde o
comportamento de cada execucao: a variante "nenhuma" tem surtos que se desfazem
(que a media suaviza), e a "sem rede-alvo" diverge e fica la. Aqui cada semente
e uma linha, na mesma escala symlog.

So le resultados/ (gerado por experimento_ablacao.py) e escreve
../media/ablacao_qmax_sementes.png. Nao altera nenhum outro arquivo.

Requer numpy e matplotlib.

Usar:
    python figura_qmax_sementes.py
    python figura_qmax_sementes.py --sementes 3
"""

import argparse
import json
import os

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RESULTADOS = os.path.join(AQUI, "resultados")
MEDIA = os.path.join(AQUI, "..", "media")

VARIANTES = ["completo", "sem-replay", "sem-alvo", "nenhuma"]
ROTULOS = {
    "completo": "completo (replay + rede-alvo)",
    "sem-replay": "sem replay",
    "sem-alvo": "sem rede-alvo",
    "nenhuma": "sem nenhum dos dois",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sementes", type=int, default=5)
    args = ap.parse_args()

    import matplotlib.pyplot as plt

    fig, eixos = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    cores = plt.get_cmap("tab10")
    teto = (1 - 0.99 ** 500) / (1 - 0.99)

    print(f"{'variante':<12} {'semente':>7} {'mediana':>9} {'p95':>9} {'pico':>9} {'% do tempo > 200':>17}")
    for ax, v in zip(eixos.flat, VARIANTES):
        for s in range(args.sementes):
            with open(os.path.join(RESULTADOS, f"{v}_s{s}.json")) as f:
                log = json.load(f)
            q = np.array(log["q_max"])
            ax.plot(log["passo_q"], q, lw=0.9, color=cores(s), label=f"semente {s}")
            print(f"{v:<12} {s:>7} {np.median(q):>9.0f} {np.percentile(q, 95):>9.0f} {q.max():>9.0f} {100 * (q > 200).mean():>16.0f}%")
        ax.axhline(teto, color="gray", ls="--", lw=1)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_title(ROTULOS[v], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)

    eixos[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    eixos[0, 0].text(30000, teto * 1.15, f"valor verdadeiro maximo ({teto:.0f})", ha="right", fontsize=8, color="gray")
    for ax in eixos[1]:
        ax.set_xlabel("passos de interacao")
    for ax in eixos[:, 0]:
        ax.set_ylabel("max_a q(S, a, w) no lote (symlog)")
    fig.suptitle("max_a q por semente: sem rede-alvo diverge e fica; sem nenhuma das duas tem surtos")
    fig.tight_layout()
    caminho = os.path.join(MEDIA, "ablacao_qmax_sementes.png")
    fig.savefig(caminho, dpi=150)
    print(f"\nfigura salva em {os.path.relpath(caminho, AQUI)}")


if __name__ == "__main__":
    main()
