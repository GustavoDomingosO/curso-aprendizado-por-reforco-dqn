"""
DQN do zero, com replay buffer e rede-alvo, no CartPole-v1.

É o Q-learning com a tabela trocada por uma rede q(s, a, w). Duas peças
manêm o treinamento de pé:

    replay buffer   guarda as transições (S, A, R', S', d) e sorteia lotes,
                    quebrando a correlação entre passos vizinhos
    rede-alvo       copia dos pesos, w-, congelada por C passos; so serve
                    para calcular o alvo y = R' + gamma (1 - d) max q(S', a', w-)

Cada uma pode ser desligada, que e o que o experimento da ablacao faz:

    --sem-replay    o "buffer" guarda so as B ultimas transicoes e o lote e
                    todas elas: mesmo tamanho de lote, mas amostras
                    consecutivas (correlacionadas)
    --sem-alvo      w- = w sempre: o alvo usa a propria rede que esta sendo
                    treinada
Requer numpy, torch e gymnasium.

Usar:
    python dqn.py
    python dqn.py --sem-replay --sem-alvo --semente 1
    python dqn.py --rapido
"""

import argparse
import collections
import random

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn


# =============================================================================
# Glossário código <-> matemática:
#   Q        -> rede treinada, q(s, a, w)       (recebe gradiente)
#   Q_alvo   -> rede congelada, q(s, a, w-)     (só calcula y, sem gradiente)
#   S, A, R  -> estado, ação, recompensa
#   S_prox   -> S'  (próximo estado)
#   d        -> 1.0 se o episódio TERMINOU de verdade, 0.0 caso contrário
#   gamma    -> γ (fator de desconto)
#   alfa     -> α (taxa de aprendizado)
#   eps      -> ε (probabilidade de explorar)
# =============================================================================


class RedeQ(nn.Module):
    """q(s, a, w) para todo a de uma vez: entrada = estado, saida = uma unidade por acao."""

    def __init__(self, n_estado, n_acoes, oculta=128):
        super().__init__()
        # MLP simples: 4 números (estado) -> 128 -> 128 -> 2 valores Q (um por ação).
        # Não há ativação na última camada: Q pode ser qualquer número real.
        self.rede = nn.Sequential(
            nn.Linear(n_estado, oculta), nn.ReLU(),
            nn.Linear(oculta, oculta), nn.ReLU(),
            nn.Linear(oculta, n_acoes),
        )

    def forward(self, S):
        # Aceita um estado (4,) -> devolve (2,)  ou um lote (Batch, 4) -> devolve (Batch, 2)
        return self.rede(S)


def acao_gulosa(Q, S):
    # Parte "argmax" da política: devolve a ação com maior Q(S, ·).
    # no_grad: só estamos escolhendo uma ação, não treinando.
    with torch.no_grad():
        return int(Q(torch.as_tensor(S, dtype=torch.float32)).argmax())


def avaliar(Q, env_id, episodios, semente):
    """Retorno medio da politica gulosa (eps = 0), em episodios separados do treino."""
    # Usa um ambiente NOVO, para não bagunçar o ambiente do treino.
    # Sem exploração (ε = 0): mede o que a rede realmente aprendeu.
    env = gym.make(env_id)
    retornos = []
    for i in range(episodios):
        S, _ = env.reset(seed=semente + 1000 + i)
        G, fim = 0.0, False
        while not fim:
            # terminated: o pêndulo caiu / saiu da pista; truncated: limite de 500 passos.
            S, R, terminated, truncated, _ = env.step(acao_gulosa(Q, S))
            G += R                      # G = retorno do episódio (soma das recompensas)
            fim = terminated or truncated
        retornos.append(G)
    env.close()
    return float(np.mean(retornos))


def treinar(env_id="CartPole-v1", passos=30000, semente=0,
            gamma=0.99, alfa=1e-3, lote=64, capacidade=10000, aquecimento=1000,
            C=100, eps_ini=1.0, eps_min=0.05, eps_passos=10000,
            replay=True, alvo=True, aval_cada=1000, aval_episodios=10,
            verboso=False):
    """Treina um agente e devolve o registro da execução (listas indexadas por passo)."""

    # PREPARAÇÃO (acontece uma vez, antes do laço)

    # Fixa as sementes para o experimento ser reproduzível.
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.set_num_threads(1)

    env = gym.make(env_id)
    n_estado = env.observation_space.shape[0]       # CartPole: 4
    n_acoes = env.action_space.n                    # CartPole: 2 (esquerda, direita)

    # Duas redes com a MESMA arquitetura:
    #   Q       -> a que treinamos (pesos w)
    #   Q_alvo  -> a cópia congelada (pesos w-), usada só para calcular y
    Q = RedeQ(n_estado, n_acoes)
    Q_alvo = RedeQ(n_estado, n_acoes)
    Q_alvo.load_state_dict(Q.state_dict())                  # w- <- w
    # Só Q é entregue ao otimizador: Q_alvo nunca recebe gradiente.
    # Adam é uma variante do SGD, com taxa de aprendizado adaptativa.
    otimizador = torch.optim.Adam(Q.parameters(), lr=alfa)

    # sem replay: o buffer so guarda o ultimo lote, e o lote é ele inteiro
    # deque com maxlen: quando enche, o item mais antigo sai sozinho (buffer circular).
    buffer = collections.deque(maxlen=capacidade if replay else lote)
    # `minimo` = quantas transições precisam existir antes de começar a treinar.
    # Com replay, espera-se `aquecimento` (1000) para ter diversidade no buffer.
    minimo = aquecimento if replay else lote

    rng = random.Random(semente)
    # Dicionário de listas para guardar as métricas e plotar depois.
    log = {"retorno_ep": [], "passo_ep": [], "passo_aval": [], "retorno_aval": [],
           "passo_q": [], "q_max": [], "perda": []}

    # Começa o primeiro episódio. S é o estado atual; G acumula o retorno do episódio.
    S, _ = env.reset(seed=semente)
    G = 0.0

    # ---------------------------------------------------------------------
    # LAÇO PRINCIPAL: um passo de interação com o ambiente por iteração
    # ---------------------------------------------------------------------
    for t in range(1, passos + 1):

        # ----- ETAPA 1: AGIR (política de comportamento ε-gulosa) -----
        # ε decai linearmente de eps_ini (1.0 = tudo aleatório) até eps_min (0.05)
        # ao longo de eps_passos passos, e depois fica fixo em eps_min.
        # politica de comportamento: eps-gulosa em relacao a q(S, ., w)
        eps = max(eps_min, eps_ini - (eps_ini - eps_min) * t / eps_passos)
        # Com probabilidade ε: ação aleatória (explora).
        # Caso contrário: argmax da rede treinada (explota).
        A = env.action_space.sample() if rng.random() < eps else acao_gulosa(Q, S)

        # ----- ETAPA 2: OBSERVAR (o ambiente responde) -----
        S_prox, R, terminated, truncated, _ = env.step(A)   # R e R_{t+1}

        # ----- ETAPA 3: GUARDAR a transição (S, A, R, S', d) no buffer -----
        # d e so `terminated`: truncar por tempo nao e fim de verdade (nao zera o futuro)
        # float(...) transforma True/False em 1.0/0.0, para entrar na conta de y.
        buffer.append((S, A, R, S_prox, float(terminated)))
        G += R
        S = S_prox          # o próximo estado vira o estado atual do passo seguinte

        # Fim de episódio (por queda OU por limite de tempo): registra o retorno
        # e reinicia o ambiente. Isso é só "contabilidade"; não é aprendizado.
        if terminated or truncated:
            log["retorno_ep"].append(G)
            log["passo_ep"].append(t)
            S, _ = env.reset()
            G = 0.0

        # ----- ETAPA 4: APRENDER (só depois do aquecimento) -----
        if len(buffer) >= minimo:

            # 4a) Sortear o lote.
            # Com replay: B transições aleatórias do buffer (quebra a correlação).
            # Sem replay: o buffer tem só as B últimas, então o lote é todo ele
            # (amostras consecutivas, correlacionadas).
            amostra = list(buffer) if not replay else rng.sample(buffer, lote)

            # 4b) "Transpor" a lista de tuplas em 5 arrays (um por componente).
            # zip(*amostra) agrupa: todos os S juntos, todos os A juntos, etc.
            Sb, Ab, Rb, S_proxb, db = (np.array(x) for x in zip(*amostra))
            # Converte para tensores do PyTorch com o tipo certo.
            # Ação é int64 porque será usada como índice no gather.
            Sb = torch.as_tensor(Sb, dtype=torch.float32)           # (B, 4)
            Ab = torch.as_tensor(Ab, dtype=torch.int64)             # (B,)
            Rb = torch.as_tensor(Rb, dtype=torch.float32)           # (B,)
            S_proxb = torch.as_tensor(S_proxb, dtype=torch.float32) # (B, 4)
            db = torch.as_tensor(db, dtype=torch.float32)           # (B,)

            # 4c) Calcular o ALVO y (o "gabarito").
            #   y = R + γ (1 - d) max_a' q(S', a', w-)
            # - no_grad: o gradiente NÃO passa por y (é o "semi-gradiente").
            # - Usa Q_alvo (w-); se --sem-alvo, usa a própria Q (alvo móvel).
            # - rede_do_alvo(S_proxb) tem formato (B, 2); .max(dim=1).values pega
            #   o maior Q entre as ações, para cada transição -> formato (B,).
            # - (1 - db) zera o termo do futuro quando o estado S' é terminal.
            # alvo y: sem gradiente (semi-gradiente), com w- (ou w, se --sem-alvo)
            with torch.no_grad():
                rede_do_alvo = Q_alvo if alvo else Q
                y = Rb + gamma * (1.0 - db) * rede_do_alvo(S_proxb).max(dim=1).values

            # 4d) Calcular a PREVISÃO q(S, A, w), com a rede treinada (COM gradiente).
            # Q(Sb) tem formato (B, 2): um Q por ação. Queremos só o Q da ação A
            # que de fato foi tomada em cada transição:
            #   Ab[:, None] -> (B, 1) índices; gather(1, ...) pega essa coluna; squeeze -> (B,)
            q = Q(Sb).gather(1, Ab[:, None]).squeeze(1)     # q(S, A, w)

            # 4e) LOSS: erro quadrático médio entre previsão e alvo.
            #   L = (1/B) Σ (y_i - q_i)²
            perda = nn.functional.mse_loss(q, y)

            # 4f) PASSO DE GRADIENTE:
            otimizador.zero_grad()   # zera gradientes acumulados do passo anterior
            perda.backward()         # calcula ∇_w L (só em Q, pois y não tem grafo)
            otimizador.step()        # ajusta os pesos w na direção que reduz a loss

            # (Só registro de métricas, a cada 100 passos.)
            # q_max: média do maior Q previsto no lote. Serve para monitorar
            # se os valores Q estão explodindo (sinal de instabilidade).
            if t % 100 == 0:
                log["passo_q"].append(t)
                log["q_max"].append(float(Q(Sb).max(dim=1).values.mean()))
                log["perda"].append(float(perda))

        # ----- ETAPA 5: SINCRONIZAR a rede-alvo -----
        # A cada C passos copia os pesos: w- <- w.
        # Entre as cópias, w- fica fixo, então o alvo y é "estacionário".
        # Com --sem-alvo, essa cópia nem acontece (a rede-alvo nem é usada).
        if alvo and t % C == 0:
            Q_alvo.load_state_dict(Q.state_dict())          # w- <- w

        # ----- ETAPA 6: AVALIAR (só mede, não treina) -----
        # A cada `aval_cada` passos, joga episódios com a política gulosa pura
        # e anota o retorno médio. Esta é a curva de aprendizado de verdade.
        if t % aval_cada == 0:
            log["passo_aval"].append(t)
            log["retorno_aval"].append(avaliar(Q, env_id, aval_episodios, semente))
            if verboso:
                print(f"passo {t:>6}  eps {eps:.2f}  retorno guloso {log['retorno_aval'][-1]:6.1f}"
                      f"  max q {log['q_max'][-1] if log['q_max'] else float('nan'):7.2f}")

    env.close()
    return log


def aleatoria(env_id, episodios, semente):
    """Linha de base: retorno medio da politica que sorteia a acao."""
    # Serve de referência: se o agente treinado não passar muito disso
    # (no CartPole, ~20 pontos), ele não aprendeu nada.
    env = gym.make(env_id)
    env.action_space.seed(semente)
    retornos = []
    for i in range(episodios):
        env.reset(seed=semente + i)
        G, fim = 0.0, False
        while not fim:
            _, R, terminated, truncated, _ = env.step(env.action_space.sample())
            G += R
            fim = terminated or truncated
        retornos.append(G)
    env.close()
    return float(np.mean(retornos))


def main():
    # Lê os argumentos da linha de comando (hiperparâmetros e as chaves da ablação).
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="CartPole-v1")
    ap.add_argument("--passos", type=int, default=30000)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--alfa", type=float, default=1e-3)
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--capacidade", type=int, default=10000)
    ap.add_argument("--C", type=int, default=100, help="periodo de copia w- <- w, em passos")
    ap.add_argument("--sem-replay", action="store_true")
    ap.add_argument("--sem-alvo", action="store_true")
    ap.add_argument("--rapido", action="store_true", help="10000 passos, para ver o laco funcionando")
    args = ap.parse_args()

    if args.rapido:
        args.passos = 10000

    print(f"{args.env} · {args.passos} passos · semente {args.semente} · "
          f"replay {'nao' if args.sem_replay else 'sim'} · rede-alvo {'nao' if args.sem_alvo else 'sim'}")
    print(f"politica aleatoria: retorno medio {aleatoria(args.env, 100, args.semente):.1f}\n")

    # Note a inversão: a flag é "--sem-replay", mas `treinar` recebe replay=True/False.
    log = treinar(args.env, passos=args.passos, semente=args.semente, gamma=args.gamma,
                  alfa=args.alfa, lote=args.lote, capacidade=args.capacidade, C=args.C,
                  replay=not args.sem_replay, alvo=not args.sem_alvo, verboso=True)

    print(f"\nretorno guloso final (media dos ultimos 10 pontos): {np.mean(log['retorno_aval'][-10:]):.1f}")


if __name__ == "__main__":
    main()