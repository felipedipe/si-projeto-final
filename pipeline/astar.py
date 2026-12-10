"""A* no mapa conhecido pelos agentes (Frente C, Contrato 3).

O mapa é o `Map` do projeto: map_data[(x, y)] = (dificuldade, victim_seq, actions_res[8]),
com coordenadas relativas à base (0, 0).

Modelo de custo, igual ao do simulador (vs/physical_agent.py::_walk):
    custo do passo = (custo_linha | custo_diag) x dificuldade da célula de DESTINO

Só se anda por células CONHECIDAS (que estão no mapa) e livres (dificuldade < VS.OBST_WALL).
"""

import heapq
import itertools
import math

from vs.constants import VS

# Mesma ordem de AbstAgent.AC_INCR e de actions_res:
# cima, cima-dir, dir, baixo-dir, baixo, baixo-esq, esq, cima-esq
DIRECOES = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)]


# ---------------------------------------------------------------- utilidades do mapa

def celula_livre(mapa, coord):
    """True se a célula está no mapa e não é parede."""
    item = mapa.get(coord)
    return item is not None and item[0] < VS.OBST_WALL


def _difs_livres(mapa):
    """Dificuldades de todas as células conhecidas que não são parede."""
    return [item[0] for item in mapa.map_data.values() if item[0] < VS.OBST_WALL]


def dificuldade_minima(mapa):
    """Menor dificuldade conhecida: é o dif_min da heurística. Não pode ser fixo (0,5 no
    75x75) porque o ambiente do teste cego pode ter descidas mais fortes.
    Mapa vazio -> 0 (h = 0, o A* vira Dijkstra)."""
    difs = _difs_livres(mapa)
    return max(0.0, min(difs)) if difs else 0.0


def dificuldade_maxima(mapa):
    """Maior dificuldade conhecida entre as células livres (o socorrista usa para a base,
    como estimativa pessimista)."""
    difs = _difs_livres(mapa)
    return max(difs) if difs else 1.0


def _custo_base(dx, dy, custo_linha, custo_diag):
    """Custo-base do passo: diagonal se mexe em x e y ao mesmo tempo, senão reto."""
    return custo_diag if (dx != 0 and dy != 0) else custo_linha


def _passo_permitido(mapa, origem, d):
    """Regra de movimento: devolve a célula de destino se dá para ir de `origem` na
    direção d, senão None. O destino tem de ser conhecido e livre, e o actions_res da
    origem não pode dizer WALL/END nessa direção. A* e Dijkstra usam a mesma regra."""
    dx, dy = DIRECOES[d]
    destino = (origem[0] + dx, origem[1] + dy)
    if not celula_livre(mapa, destino):
        return None
    acoes = mapa.get(origem)[2]
    if acoes is not None and len(acoes) == 8 and acoes[d] in (VS.WALL, VS.END):
        return None
    return destino


def vizinhos(mapa, coord, custo_linha=1.0, custo_diag=1.5):
    """Gera (vizinho, (dx, dy), custo_do_passo) para os 8 vizinhos alcançáveis."""
    for d, (dx, dy) in enumerate(DIRECOES):
        viz = _passo_permitido(mapa, coord, d)
        if viz is not None:
            yield viz, (dx, dy), _custo_base(dx, dy, custo_linha, custo_diag) * mapa.get(viz)[0]


# ---------------------------------------------------------------- heurística

def heuristica(a, b, custo_linha=1.0, custo_diag=1.5, dif_min=0.5):
    """Distância octile x dif_min: custo do melhor caminho possível SEM paredes e com
    TODAS as células na dificuldade mínima (diagonais primeiro, o resto em linha reta).
    Admissível: nenhum caminho real tem menos passos que a octile, e nenhum passo custa
    menos que custo-base x dif_min.
    Consistente: um passo de custo-base b muda a octile em no máximo b, então
    h(n) <= b*dif_min + h(n') <= c(n, n') + h(n').
    min(custo_diag, 2*custo_linha): se a diagonal fosse mais cara que dois passos retos,
    o melhor caminho nunca usaria diagonal."""
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    menor, maior = min(dx, dy), max(dx, dy)
    diag = min(custo_diag, 2 * custo_linha)
    return dif_min * (diag * menor + custo_linha * (maior - menor))


# ---------------------------------------------------------------- A*

def astar(mapa, inicio, fim, custo_linha=1.0, custo_diag=1.5, dif_min=0.5):
    """Caminho mais barato SÓ por células conhecidas do mapa.
    Retorna (passos, custo): passos = [(dx, dy), ...];
            ([], 0.0) se inicio == fim; (None, inf) se não houver caminho."""
    inicio, fim = tuple(inicio), tuple(fim)
    if not celula_livre(mapa, inicio) or not celula_livre(mapa, fim):
        return None, math.inf
    if inicio == fim:
        return [], 0.0

    g = {inicio: 0.0}              # g(n): melhor custo conhecido desde o início
    pai = {inicio: None}           # pai[n] = (célula anterior, passo (dx, dy))
    fechados = set()
    desempate = itertools.count()  # evita comparar tuplas de células no heap
    # fila de prioridade: (f = g + h, -g, desempate, célula). Em empate de f, sai primeiro
    # o de maior g, que tende a estar mais perto do fim (expande menos nós)
    aberta = [(heuristica(inicio, fim, custo_linha, custo_diag, dif_min), 0.0, next(desempate), inicio)]

    while aberta:
        _, _, _, atual = heapq.heappop(aberta)
        if atual in fechados:      # entrada antiga (já achamos caminho melhor antes)
            continue
        if atual == fim:           # teste na SAÍDA da fila (não ao inserir): só aqui g é ótimo
            return _reconstroi(pai, fim), g[fim]
        fechados.add(atual)        # h consistente -> g[atual] já é ótimo

        for viz, passo, custo in vizinhos(mapa, atual, custo_linha, custo_diag):
            if viz in fechados:
                continue
            novo_g = g[atual] + custo
            if novo_g < g.get(viz, math.inf):   # achou caminho melhor até viz
                g[viz] = novo_g
                pai[viz] = (atual, passo)
                f = novo_g + heuristica(viz, fim, custo_linha, custo_diag, dif_min)
                heapq.heappush(aberta, (f, -novo_g, next(desempate), viz))

    return None, math.inf


def _reconstroi(pai, fim):
    """Segue os pais do fim até o início e devolve os passos (dx, dy) na ordem de ida."""
    passos = []
    no = fim
    while pai[no] is not None:
        anterior, passo = pai[no]
        passos.append(passo)
        no = anterior
    passos.reverse()
    return passos


# ---------------------------------------------------------------- apoio à execução do socorro

def custos_para(mapa, destino, custo_linha=1.0, custo_diag=1.5):
    """Dijkstra ao contrário a partir de `destino`: devolve {célula: custo mínimo célula -> destino}
    para TODAS as células que alcançam o destino. É o mesmo custo que o A* daria
    (Dijkstra = A* com h = 0), calculado de uma vez só. O socorrista usa com destino = base
    para saber, em cada vítima, quanto custa voltar."""
    destino = tuple(destino)
    if not celula_livre(mapa, destino):
        return {}
    dist = {destino: 0.0}
    fechados = set()
    desempate = itertools.count()
    heap = [(0.0, next(desempate), destino)]
    while heap:
        d, _, w = heapq.heappop(heap)
        if w in fechados:
            continue
        fechados.add(w)
        dif_w = mapa.get(w)[0]                  # o passo u -> w paga a dificuldade de w
        for k, (dx, dy) in enumerate(DIRECOES):
            u = (w[0] - dx, w[1] - dy)          # u --(dx, dy)--> w
            if u in fechados or not celula_livre(mapa, u):
                continue
            if _passo_permitido(mapa, u, k) != w:   # mesma regra de movimento do A*
                continue
            nd = d + _custo_base(dx, dy, custo_linha, custo_diag) * dif_w
            if nd < dist.get(u, math.inf):
                dist[u] = nd
                heapq.heappush(heap, (nd, next(desempate), u))
    return dist


def custo_caminho(mapa, inicio, passos, custo_linha=1.0, custo_diag=1.5):
    """Recalcula o custo de uma lista de passos (inf se algum passo for inválido).
    Usado no autoteste para conferir o custo devolvido pelo A*."""
    x, y = inicio
    total = 0.0
    for dx, dy in passos:
        d = DIRECOES.index((dx, dy))
        destino = _passo_permitido(mapa, (x, y), d)
        if destino is None:
            return math.inf
        total += _custo_base(dx, dy, custo_linha, custo_diag) * mapa.get(destino)[0]
        x, y = destino
    return total


# ---------------------------------------------------------------- autoteste

def _autoteste(n_mapas=20, pares_por_mapa=20, lado=30, semente=0):
    """Compara o A* com o Dijkstra reverso (implementação independente) em mapas aleatórios
    com paredes, células desconhecidas e dificuldades em [0.3, 3]."""
    import random
    import time

    class _Mapa:  # imita só o que este módulo usa do map.Map: map_data e get()
        def __init__(self):
            self.map_data = {}

        def get(self, c):
            return self.map_data.get(c)

    rnd = random.Random(semente)
    erros, total, sem_caminho = 0, 0, 0
    t0 = time.time()
    for _ in range(n_mapas):
        grade = {}
        for x in range(lado):
            for y in range(lado):
                grade[(x, y)] = VS.OBST_WALL if rnd.random() < 0.2 else round(rnd.uniform(0.3, 3.0), 2)
        mapa = _Mapa()
        for (x, y), dif in grade.items():
            if dif < VS.OBST_WALL and rnd.random() < 0.15:
                continue  # célula livre que nenhum explorador visitou
            acoes = []
            for dx, dy in DIRECOES:
                v = (x + dx, y + dy)
                acoes.append(VS.END if v not in grade else VS.WALL if grade[v] >= VS.OBST_WALL else VS.CLEAR)
            mapa.map_data[(x, y)] = (dif, VS.NO_VICTIM, acoes)
        livres = [c for c in mapa.map_data if celula_livre(mapa, c)]
        dmin = dificuldade_minima(mapa)
        for _ in range(pares_por_mapa):
            a, b = rnd.choice(livres), rnd.choice(livres)
            passos, custo = astar(mapa, a, b, 1.0, 1.5, dmin)
            ref = custos_para(mapa, b, 1.0, 1.5).get(a, math.inf)
            total += 1
            if passos is None:
                sem_caminho += 1
                ok = ref == math.inf
            else:
                ok = (abs(custo - ref) < 1e-9 and
                      abs(custo_caminho(mapa, a, passos, 1.0, 1.5) - custo) < 1e-9)
            if not ok:
                erros += 1
                print(f"ERRO {a}->{b}: astar={custo} dijkstra={ref}")
    print(f"autoteste A*: {total} pares, {sem_caminho} sem caminho, {erros} erros, "
          f"{time.time() - t0:.2f}s")
    return erros == 0


if __name__ == "__main__":
    # rodar da raiz do repo: python -m pipeline.astar
    raise SystemExit(0 if _autoteste() else 1)
