"""
B5 — Sequenciamento do socorro (T4 do Murilo), em forma de função.

    sequenciar(pts, pesos, inicio=(0, 0), fim=(0, 0), semente=42) -> ordem (índices de pts)

Algoritmo Genético sobre permutações:
  * indivíduo  = ordem de visita das vítimas;
  * custo      = distância total (inicio -> vítimas -> fim)
                 + BETA * chegada média ponderada pela triagem
    "chegada" de uma vítima = distância percorrida até ela. Peso: vermelho 3, amarelo 2, verde 1,
    preto 0. Assim o AG encurta o trajeto E puxa os mais graves para o começo da rota — importante
    porque o socorrista corta a rota quando o tempo acaba (config restrita);
  * seleção por torneio (3), crossover OX (order crossover), mutação por inversão de trecho
    (= movimento 2-opt) ou troca de duas posições, elitismo (2);
  * população inicial semeada com duas heurísticas: vizinho mais próximo e vizinho mais próximo
    por classe de prioridade;
  * no fim, busca local 2-opt no melhor indivíduo (ótimo local).
Distância euclidiana (sem paredes): o custo real quem calcula é o A* da Frente C.

Parâmetros reduzidos em relação à T4 (lá eram 150 indivíduos, 1500 gerações, 5 execuções) para o
planejamento rodar em poucos segundos dentro do simulador; o 2-opt final compensa.
"""
import numpy as np

PESO_PRIORIDADE = {2: 3, 1: 2, 0: 1, 3: 0}   # vermelho > amarelo > verde > preto
BETA = 1.0                                   # peso da chegada ponderada no custo (0 = só distância)

AG = dict(
    populacao=80,
    geracoes=300,
    paciencia=80,      # para se o melhor custo não melhora por esse número de gerações
    torneio=3,
    p_crossover=0.9,
    p_mutacao=0.3,
    elite=2,
    execucoes=2,       # execuções independentes (sementes diferentes); fica a melhor
)


# ------------------------------------------------------------------ custo

def custo(perms, pts, pesos, inicio, fim, beta=BETA):
    """perms: (P, n). Trajeto: inicio -> pts[perm] -> fim.
    Devolve (custo, distância total, chegada média ponderada), cada um com shape (P,)."""
    P, n = perms.shape
    seq = pts[perms]                                                   # (P, n, 2)
    caminho = np.concatenate([np.broadcast_to(inicio, (P, 1, 2)), seq,
                              np.broadcast_to(fim, (P, 1, 2))], axis=1)
    seg = np.linalg.norm(np.diff(caminho, axis=1), axis=2)             # (P, n+1)
    acum = np.cumsum(seg, axis=1)
    dist = acum[:, -1]
    chegada = acum[:, :n]                                              # distância até cada vítima
    soma_w = pesos.sum()
    cheg_pond = (pesos[perms] * chegada).sum(axis=1) / soma_w if soma_w > 0 else np.zeros(P)
    return dist + beta * cheg_pond, dist, cheg_pond


# ------------------------------------------------------------------ heurísticas (sementes)

def vizinho_mais_proximo(pts, inicio):
    livre = np.ones(len(pts), bool)
    atual, rota = inicio, []
    for _ in range(len(pts)):
        d = np.linalg.norm(pts - atual, axis=1)
        d[~livre] = np.inf
        j = int(np.argmin(d))
        rota.append(j)
        livre[j] = False
        atual = pts[j]
    return np.array(rota, dtype=int)


def vizinho_por_prioridade(pts, pesos, inicio):
    """Vizinho mais próximo dentro de cada classe de peso, da maior para a menor."""
    rota, atual = [], inicio
    for p in sorted(set(pesos.tolist()), reverse=True):
        idx = np.flatnonzero(pesos == p)
        sub = vizinho_mais_proximo(pts[idx], atual)
        rota.extend(idx[sub].tolist())
        atual = pts[rota[-1]]
    return np.array(rota, dtype=int)


# ------------------------------------------------------------------ operadores do AG

def ox(p1, p2, rng):
    """Order crossover: copia p1[a:b] e completa com os genes de p2 na ordem em que aparecem."""
    n = len(p1)
    a, b = sorted(rng.choice(n + 1, 2, replace=False))
    filho = np.empty(n, dtype=p1.dtype)
    filho[a:b] = p1[a:b]
    usado = np.zeros(n, bool)
    usado[p1[a:b]] = True
    resto = p2[~usado[p2]]
    filho[:a] = resto[:a]
    filho[b:] = resto[a:]
    return filho


def mutar(ind, rng):
    i, j = sorted(rng.choice(len(ind), 2, replace=False))
    if rng.random() < 0.5:
        ind[i:j + 1] = ind[i:j + 1][::-1]   # inversão de trecho (movimento 2-opt)
    else:
        ind[i], ind[j] = ind[j], ind[i]     # troca de duas posições
    return ind


def algoritmo_genetico(pts, pesos, inicio, fim, rng, iniciais):
    n, P = len(pts), AG["populacao"]
    pop = np.array([rng.permutation(n) for _ in range(P)])
    for k, ind in enumerate(iniciais):
        pop[k] = ind
    fit = custo(pop, pts, pesos, inicio, fim)[0]
    melhor, sem_melhora = np.inf, 0
    for _ in range(AG["geracoes"]):
        ordem = np.argsort(fit)
        if fit[ordem[0]] < melhor - 1e-9:
            melhor, sem_melhora = fit[ordem[0]], 0
        else:
            sem_melhora += 1
            if sem_melhora >= AG["paciencia"]:
                break
        nova = [pop[i].copy() for i in ordem[:AG["elite"]]]
        cand = rng.integers(0, P, size=(P, 2, AG["torneio"]))           # torneio de 3, dois pais
        pais = cand[np.arange(P)[:, None], np.arange(2)[None, :], np.argmin(fit[cand], axis=2)]
        for a, b in pais[: P - AG["elite"]]:
            filho = ox(pop[a], pop[b], rng) if rng.random() < AG["p_crossover"] else pop[a].copy()
            if rng.random() < AG["p_mutacao"]:
                filho = mutar(filho, rng)
            nova.append(filho)
        pop = np.array(nova)
        fit = custo(pop, pts, pesos, inicio, fim)[0]
    return pop[np.argmin(fit)]


def busca_local_2opt(rota, pts, pesos, inicio, fim):
    """Aplica a melhor inversão de trecho (2-opt) enquanto alguma melhorar o custo."""
    n = len(rota)
    if n < 3:
        return rota
    i_idx, j_idx = np.triu_indices(n, k=1)
    pos = np.arange(n)
    dentro = (pos >= i_idx[:, None]) & (pos <= j_idx[:, None])
    origem = np.where(dentro, i_idx[:, None] + j_idx[:, None] - pos, pos)  # todas as inversões
    atual = float(custo(rota[None], pts, pesos, inicio, fim)[0][0])
    while True:
        cand = rota[origem]
        c = custo(cand, pts, pesos, inicio, fim)[0]
        k = int(np.argmin(c))
        if c[k] >= atual - 1e-9:
            return rota
        rota, atual = cand[k], float(c[k])


# ------------------------------------------------------------------ função principal

def sequenciar(pts, pesos, inicio=(0.0, 0.0), fim=(0.0, 0.0), semente=42):
    """pts: (n, 2) posições; pesos: (n,) peso de prioridade de cada vítima.
    Devolve a ordem de visita (array de índices de pts)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    pesos = np.asarray(pesos, float)
    inicio, fim = np.asarray(inicio, float), np.asarray(fim, float)
    n = len(pts)
    if n <= 1:
        return np.arange(n)
    if n == 2:
        perms = np.array([[0, 1], [1, 0]])
        return perms[int(np.argmin(custo(perms, pts, pesos, inicio, fim)[0]))]

    iniciais = (vizinho_mais_proximo(pts, inicio), vizinho_por_prioridade(pts, pesos, inicio))
    melhor_rota, melhor_custo = None, np.inf
    for e in range(AG["execucoes"]):
        rng = np.random.default_rng(semente + e)
        rota = algoritmo_genetico(pts, pesos, inicio, fim, rng, iniciais)
        rota = busca_local_2opt(rota, pts, pesos, inicio, fim)
        c = float(custo(rota[None], pts, pesos, inicio, fim)[0][0])
        if c < melhor_custo:
            melhor_rota, melhor_custo = rota, c
    return melhor_rota


def sequenciar_socorrista(df, clusters, semente=42):
    """Rota de UM socorrista: os seus clusters na ordem de prioridade (vinda da atribuição) e,
    dentro de cada cluster, a ordem do AG. Cada cluster começa onde o anterior terminou e o AG
    considera a volta à base no fim (se o tempo acabar, o socorrista já está indo para casa).
    Devolve a lista de seq na ordem de socorro."""
    rota, atual = [], np.zeros(2)
    for c in clusters:
        sub = df[df["cluster"] == c]
        pts = sub[["x", "y"]].to_numpy(float)
        pesos = sub["tri"].map(PESO_PRIORIDADE).to_numpy(float)
        ordem = sequenciar(pts, pesos, inicio=atual, fim=(0.0, 0.0), semente=semente + 1000 * int(c))
        rota.extend(sub["seq"].to_numpy()[ordem].tolist())
        atual = pts[ordem[-1]]
    return [int(s) for s in rota]


def distancia_rota(df, rota):
    """Distância euclidiana base -> vítimas (na ordem) -> base. Só para relatório/comparação."""
    if not rota:
        return 0.0
    pos = df.set_index("seq").loc[rota, ["x", "y"]].to_numpy(float)
    caminho = np.vstack([[0.0, 0.0], pos, [0.0, 0.0]])
    return float(np.linalg.norm(np.diff(caminho, axis=0), axis=1).sum())
