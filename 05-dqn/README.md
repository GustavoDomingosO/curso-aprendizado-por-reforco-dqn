# DQN: _replay buffer_ e rede-alvo

Autoria: Gustavo Domingos · 2026 · PPGI071 Aprendizado por Reforço (UFAL)
Referência: Lapan (2024), cap. 6

> **Ideia central:** o DQN é o Q-learning com a tabela trocada por uma rede neural. Treinar uma rede com os dados do próprio agente quebra duas hipóteses do aprendizado supervisionado: amostras quase independentes e alvo fixo. O _replay buffer_ resolve a primeira, e a rede-alvo resolve a segunda.

## Motivação

Nas aulas 01 a 03, $q_\pi(s,a)$ era uma tabela com uma linha por estado e uma coluna por ação. Isso funciona quando $\mathcal{S}$ é pequeno e discreto. Mas e em problemas onde o espaço é significantemente maior ?

No CartPole, o estado é $S_t \in \mathbb{R}^4$: posição e velocidade do carrinho, ângulo e velocidade angular do mastro. Há infinitos estados, e o agente nunca visita o mesmo estado duas vezes. Uma tabela não tem como existir.

A saída é tratar o problema como uma regressão: em vez de guardar um valor para cada par (estado, ação) numa tabela, treina-se uma função não linear (normalmente uma rede neural profunda) que recebe o estado (e a ação) e estima o valor Q. Além disso estados parecidos recebem valores parecidos, e a abordagem funciona até com entradas complexas, como imagens de tela (para problemas como jogos de Atari).

## Onde isto se encaixa

**1. Classificação.**

| Eixo | Resposta | Justificativa |
|---|---|---|
| Tabular × aproximação | aproximação | $q$ é uma rede, não uma tabela |
| _Model-free_ × _model-based_ | _model-free_ | nunca estimamos $p(s',r \mid s,a)$, apenas aprendemos o $Q$|
| _On-policy_ × _off-policy_ | _off-policy_ | o alvo usa $\max_{a'}$ (política gulosa), mas os dados vêm de uma política $\varepsilon$-gulosa, e de versões antigas dela (_replay buffer_) |
| Predição × controle | controle | queremos a política, não só avaliar uma dada |
| Episódica × contínua | episódica | o CartPole termina; por isso o `done` aparece no alvo |

**2. Genealogia.** O DQN descende do Q-learning (Lapan §6). A ideia é a mesma, atualizar uma estimativa a partir de outra estimativa, utilizando a Equação de Bellman como regra de atualização. Mas DQN é uma atualização que permite lidar com casos com muitos estados. Uma atualização embaixo da outra:

    nova estimativa = estimativa antiga + taxa de aprendizado × (alvo - estimativa antiga)
$$\text{Q-learning:}\quad Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha \Big[ R_{t+1} + \gamma \max_{a'} Q(S_{t+1},a') - Q(S_t,A_t) \Big]$$

    novos pesos = pesos antigos + taxa de aprendizado × (alvo − previsão) × direção que aumenta a previsão
$$\text{DQN:}\quad \mathbf{w} \leftarrow \mathbf{w} + \alpha \Big[ \underbrace{R_{t+1} + \gamma \max_{a'} \hat q(S_{t+1},a',\mathbf{w}^-)}_{y} - \hat q(S_t,A_t,\mathbf{w}) \Big] \nabla_\mathbf{w} \hat q(S_t,A_t,\mathbf{w})$$

O que muda:


1. **Representação do valor**: a entrada $Q(s,a)$ da tabela vira $\hat q(s,a,\mathbf{w})$, e "atualizar a entrada" vira "dar um passo de gradiente nos pesos".
2. **Alvo**: o $\hat q$ dentro do $\max$ usa pesos congelados $\mathbf{w}^-$ (a rede-alvo), e não os pesos que estão sendo treinados.
Adicionar uma imagem de ilustração (para o buffer)
3. **De onde vêm as transições**: em vez de usar a transição que acabou de acontecer, sorteamos um lote do _replay buffer_.

Sem as mudanças 2 e 3, o que sobra é o Q-learning com uma rede no lugar da tabela que torna o modelo ineficiente como demonstrado no experimento de ablação.

**3. Tabela de símbolos.** O texto e o código usam os da disciplina (S&B). Lapan usa outros:

| Lapan | Neste material | O que é |
|---|---|---|
| $s, a, r, s'$ | $S_t, A_t, R_{t+1}, S_{t+1}$ | transição; $R_{t+1}$ resulta de $A_t$ |
| $Q(s,a;\theta)$ | $\hat q(s,a,\mathbf{w})$ | rede com pesos $\mathbf{w}$ (no código, `Q`) |
| $\theta^-$ | $\mathbf{w}^-$ | pesos da rede-alvo |
| $D$, $\mathcal{D}$ | `buffer` | _replay buffer_ |
| $\varepsilon$ | $\varepsilon$ | probabilidade de ação aleatória |
| `done` | $d \in \{0,1\}$ | 1 se $S_{t+1}$ é terminal |
| $\mathcal{L}(\theta)$ | $\mathcal{L}(\mathbf{w})$ | perda do lote |

**4. Hipóteses.** O que o método assume, e o que acontece quando cai. Utilizando o CartPole como referência:

- **Estado markoviano.** Se $S_t$ não contém velocidade (só posição), a rede não distingue estados que pedem ações opostas. Por isso o DQN de Atari empilha 4 quadros (Lapan §6).
- **Amostras quase independentes e identicamente distribuídas (i.i.d.).** É a hipótese do gradiente estocástico. Em RL, $S_{t+1}$ é vizinho de $S_t$, e as amostras seguidas são correlacionadas. Sem o _buffer_, a rede se ajusta ao trecho recente e esquece o resto.
- **Alvo aproximadamente estacionário.** O alvo $y$ depende dos pesos $\mathbf{w}$, que muda a cada passo. Sem a rede-alvo, perseguimos um alvo que se move com cada passo que damos.
- **Ações discretas e poucas.** O $\max_{a'}$ é uma enumeração, ou seja, a rede calcula o Q(s,a) de cada a e $\max_{a'}$ pega o maior, isso falha com ações contínuas [-1,1] por exemplo.

Ilustração da topologia da rede usando a notação.

## A ideia

Em problemas com estados contínuos ou grandes, queremos substituir a tabela do Q-Learning por uma função que consegue estimar o $Q(s,a)$ a partir do estado s. Ou seja, ao invés de calcular o valor na 'planilha', estamos otimizando uma função que 'calcula' o $Q(s,a)$ para cada $a$ dado um $s$

Dois problemas aparecem:

1. **O alvo muda a cada passo.** O "gabarito" $y$ é calculado com a própria rede. Cada passo de gradiente muda o gabarito do passo seguinte. A solução é **congelar uma cópia** da rede por um tempo e usá-la só para calcular $y$. Essa é a _rede-alvo_
2. **As experiências vêm em ordem.** Os exemplos vêm de momentos seguintes no tempo, isso faz com que o modelo fique enviesado com o trecho atual e esquece dos trechos anteriores. A solução é **guardar as transições e sortear** lotes aleatórios, dessa forma as experiências por passo são diversificadas, levando a um aprendizado mais eficiente. Esse é o _replay buffer_.

Cada solução tem um preço. A rede-alvo faz o aprendizado propagar mais devagar. O _buffer_ usa memória e traz dados "velhos", gerados por uma política que já mudou, o que só é permitido porque o método é _off-policy_.

## Formalização

**Ponto de partida.** A equação de otimalidade de Bellman para $q_*$ (S&B § 3.6) diz que o valor ótimo de $(s,a)$ é a recompensa esperada mais o desconto vezes o melhor valor do estado seguinte:

$$q_*(s,a) = \mathbb{E}\Big[ R_{t+1} + \gamma \max_{a'} q_*(S_{t+1},a') \,\Big|\, S_t = s, A_t = a \Big]$$

O Q-learning tabular transforma essa igualdade em uma regra de atualização: aproxima o lado direito por **uma amostra** e anda um passo $\alpha$ em direção a ela.

**Com aproximação.** Queremos $\hat q(s,a,\mathbf{w}) \approx q_*(s,a)$. Chamamos de **alvo** a amostra do lado direito:

$$y = R_{t+1} + \gamma (1 - d) \max_{a'} \hat q(S_{t+1},a',\mathbf{w}^-)$$

O fator $(1-d)$ zera o termo de _bootstrapping_ quando $S_{t+1}$ é terminal: no fim do episódio não há futuro. Esquecê-lo é um erro clássico, e faz o agente superestimar o valor dos estados finais.

Como em regressão, minimizamos o erro quadrático médio sobre um lote de $B$ transições sorteadas do _buffer_:

$$\mathcal{L}(\mathbf{w}) = \frac{1}{B} \sum_{i=1}^{B} \Big( y_i - \hat q(s_i,a_i,\mathbf{w}) \Big)^2$$

**Por que é "semi" gradiente.** O gradiente de $\mathcal{L}$ **não** passa por $y$. Tratamos $y$ como constante, e é isso que a rede-alvo torna natural: $y$ depende de $\mathbf{w}^-$, que não é a variável de otimização. O resultado é a atualização do DQN, vista na genealogia, em forma de lote.

**Rede-alvo.** A cada $C$ passos, copiamos $\mathbf{w}^- \leftarrow \mathbf{w}$. Entre as cópias, $y$ é uma função fixa de $(R_{t+1}, S_{t+1})$, e a regressão tem um alvo estacionário por $C$ passos.

**Política de comportamento.** Os dados vêm de uma política $\varepsilon$-gulosa em relação a $\hat q(\cdot,\cdot,\mathbf{w})$:

$$A_t = \begin{cases} \text{ação aleatória} & \text{com probabilidade } \varepsilon \\ \arg\max_a \hat q(S_t,a,\mathbf{w}) & \text{caso contrário} \end{cases}$$

## Pseudocódigo

```
DQN com replay buffer e rede-alvo, estimando q_* (versão deste material)

Parâmetros: α (passo), γ, ε (decai de ε_0 a ε_min), B (tamanho do lote),
            N (capacidade do buffer), C (período de cópia), L (tamanho mínimo p/ treinar)
Inicializar pesos w de q̂(s, a, w) arbitrariamente; w⁻ ← w
Inicializar buffer vazio com capacidade N

Repetir (para cada episódio):
    S ← estado inicial
    Repetir (para cada passo do episódio):
        A ← ε-guloso em relação a q̂(S, ·, w)
        Executar A; observar R', S', d      (R' é R_{t+1}; d = 1 se S' é terminal)
        Guardar (S, A, R', S', d) no buffer
        S ← S'
        Se |buffer| ≥ L:
            Sortear lote {(Sᵢ, Aᵢ, Rᵢ', S'ᵢ, dᵢ)} de tamanho B do buffer
            yᵢ ← Rᵢ' + γ (1 − dᵢ) max_a' q̂(S'ᵢ, a', w⁻)
            w ← w + α · (1/B) Σᵢ [yᵢ − q̂(Sᵢ, Aᵢ, w)] ∇_w q̂(Sᵢ, Aᵢ, w)
        A cada C passos: w⁻ ← w
    até S ser terminal
```


## Nota: Checar qual a intuição do sorteio do buffer; 


> **Nota:** o laço acima mistura "agir" e "treinar" um passo de cada. Isso é uma escolha (a de Lapan, cap. 6).

## Implementação

O que o pseudocódigo esconde. Os valores abaixo são os padrões de [`scripts/dqn.py`](./scripts/dqn.py), no CartPole-v1:

| Hiperparâmetro | Valor | Símbolo |
|---|---|---|
| passos de interação | 30 000 | |
| desconto | 0,99 | $\gamma$ |
| passo de aprendizado | $10^{-3}$ (Adam) | $\alpha$ |
| tamanho do lote | 64 | $B$ |
| capacidade do _buffer_ | 10 000 | $N$ |
| mínimo para começar a treinar | 1 000 transições | $L$ |
| período de cópia da rede-alvo | 100 passos | $C$ |
| $\varepsilon$ | 1,0 → 0,05, linear em 10 000 passos | |

- **Rede.** Perceptron multicamadas $4 \to 128 \to 128 \to 2$ com ReLU. A saída tem uma unidade por ação, de modo que **uma** passada devolve $\hat q(s,a,\mathbf{w})$ para todo $a$. É o que faz o $\max_{a'}$ custar uma passada, e não $|\mathcal{A}|$.
- **_Buffer_.** Uma `collections.deque(maxlen=N)` e sorteio uniforme sem reposição dentro do lote. Quando enche, as transições mais antigas saem.
- **_Warm-up_.** Só treinamos depois de $L$ transições. Antes disso, o lote repetiria as mesmas poucas amostras.
- **$\varepsilon$.** Decai linearmente. Se decair rápido demais, o agente passa a explorar só o que já "acha" bom.
- **Adam no lugar do SGD.** O pseudocódigo escreve o passo de gradiente simples ($\mathbf{w} \leftarrow \mathbf{w} + \alpha\,\delta\,\nabla\hat q$). O código usa Adam, como Lapan. O alvo e a perda são os mesmos; muda só como o gradiente vira passo.

## Experimento: o _replay buffer_ e a rede-alvo importam mesmo?

**Pergunta.** Cada uma das duas peças é necessária para o DQN aprender o CartPole?

**Desenho.** Ablação em 2×2, com a mesma rede, os mesmos hiperparâmetros e **5 sementes por variante** (0 a 4):

| Variante | _Replay buffer_ | Rede-alvo |
|---|:---:|:---:|
| completo | sim | sim |
| sem _replay_ | não (lote = as $B$ últimas transições) | sim |
| sem rede-alvo | sim | não ($\mathbf{w}^- = \mathbf{w}$ sempre) |
| nenhuma | não | não |

A linha de base fora das variantes é a política aleatória (retorno médio de 21,9 no CartPole-v1). Mede-se o retorno da política gulosa ($\varepsilon = 0$), em 10 episódios de avaliação a cada 1 000 passos, e a média de $\max_a \hat q(S,a,\mathbf{w})$ nos lotes de treino. A segunda medida é o diagnóstico do mecanismo: no CartPole-v1, com $R_{t+1} = 1$ por passo, $\gamma = 0{,}99$ e corte em 500 passos, o valor verdadeiro de um estado nunca passa de $(1 - \gamma^{500})/(1 - \gamma) \approx 99{,}3$.

**O que esperávamos, antes de rodar.** Que o completo chegasse ao teto de 500; que "sem _replay_" aprendesse mais devagar e desabasse de forma intermitente (gradientes de passos vizinhos apontam na mesma direção e a rede esquece o outro lado); que "sem rede-alvo" oscilasse e divergisse (cada passo muda o alvo do seguinte); e que "nenhuma" fosse a pior.

**O que foi medido** (`python experimento_ablacao.py`):

<!-- Nota: Checar o gráfico sem os dois -->

![retorno](./media/ablacao_retorno.png)

_Figura 1: retorno da política gulosa, média e faixa min–máx de 5 sementes._

![max q](./media/ablacao_qmax.png)

_Figura 2: $\max_a \hat q(S,a,\mathbf{w})$ médio nos lotes, em escala symlog. A linha tracejada é o valor verdadeiro máximo (~99)._

![max q por semente](./media/ablacao_qmax_sementes.png)

_Figura 3: a mesma medida da figura 2, uma linha por semente (`python figura_qmax_sementes.py`). A média da figura 2 esconde o comportamento de cada execução: "sem rede-alvo" diverge e fica entre $10^2$ e $10^5$ o tempo todo; "sem nenhum dos dois" tem surtos de $10^3$ a $10^4$ e quedas abaixo de zero, e as sementes não convergem para o mesmo valor._

| Variante | retorno final (média ± dp, 5 sementes) | melhor ponto | $\max_a \hat q$ final |
|---|---:|---:|---:|
| completo | 405,8 ± 98,6 | 500,0 | 102,6 |
| sem _replay_ | 348,6 ± 66,4 | 473,1 | 91,1 |
| sem rede-alvo | 271,7 ± 29,4 | 499,8 | **32 477** |
| nenhuma | 158,0 ± 61,4 | 442,5 | 74,2 |
| aleatória | 21,9 | | |

"Retorno final" é a média dos 10 últimos pontos de avaliação de cada execução; "melhor ponto" é o máximo de cada execução, média das sementes.

**Análise.**

1. **A rede-alvo faz o que a teoria prevê, e a figura 2 mostra isso sem ambiguidade.** Sem ela, o $\max_a \hat q$ passa de $10^3$ em poucos milhares de passos e chega a ~$10^4$–$10^5$, quando o valor verdadeiro não passa de 99. O alvo é calculado com a rede que ele próprio treina, o $\max$ escolhe o maior erro, e a estimativa se realimenta. Com a rede-alvo, o $\max_a \hat q$ sobe suavemente até ~100 e para.
2. **O _replay buffer_ afeta a instabilidade**: Na linha sem o _replay buffer_ podemos ver que o treino está mais instável, com pequenas variações sobre o caminho, enquanto isso não causou efeitos signficativos nesse caso (possívelmente por que o loto foi muito grande e já cobria uma variedade boa dos dados), ainda é possível perceber que sem ela o modelo tem resultados piores.

## Limites

<!-- Exemplo em que não é ideal utilizar o DQN -->

- **Superestimação.** O $\max_{a'}$ aplicado a estimativas ruidosas é enviesado para cima.
- **_Replay_ uniforme.** Trata todas as transições como igualmente úteis, uma transição onde a rede já acerta o alvo quase não gera gradiante, não há o que aprender.
- **Ações contínuas.** O $\max_{a'}$ é enumerável. Para ações contínuas o modelo falha.
- **Sem garantia de convergência.** Aproximação de funções, Boostrapping (alvo usa a própria estimativa) e o Treinamento off-policy (dados vem de uma política diferente da que se avalia) individualmente não são um grande problema, mas unidos podem causar divergência (Q cresce sem limites em vez de se aproximarem do correto) no agente. Rede-alvo e Replay Buffer ajudam mas não resolvem o problema.
- **Eficiência de amostras e sensibilidade.** O DQN usa muitas interações e é sensível aos hiperparâmetros ($\alpha$, $C$, $N$, $\varepsilon$), o que se vê na variância entre sementes.
- **Memória.** O _buffer_ guarda estados brutos. Em Atari, a 1 milhão de transições, isso pesa.

## Referências

- SUTTON, R. S.; BARTO, A. G. _Reinforcement Learning: An Introduction_. 2 ed. MIT Press, 2018. § 3.6 (otimalidade), § 6.5 (Q-learning), § 6.7 (viés de maximização), § 9.3 (semi-gradiente), § 11.3 (tríade mortal), § 16.5 (DQN em Atari).
- LAPAN, M. _Deep Reinforcement Learning Hands-On_. 3 ed. Packt, 2024. Cap. 6 (DQN).

**Divergências entre fontes.**
- _Notação._ Ver a tabela de símbolos.

**Uso de IA generativa.** Claude Code foi usado para gerar a estruturar do texto e código, que foi revisado e adaptado manualmente.
