# Exploração:
# Usamos uma estratégia de exploração baseada no online DFS
# (DFS sem conhecer todo o mapa). Dividimos 5 direções igualmente
# espaçadas para a direção inicial dos exploradores, e a cada novo ramo
# a ser explorado, aleatorizamos qual vizinho escolher entre as 8 direções
# disponíveis.

# A rota de volta é salva numa pilha para cada explorador, fazendo backtrack
# quando chega ao fim de um ramo. Não há coordenação ENTRE exploradores. O custo
# da volta é calculado a cada passo do explorador e ele só avança caso haja
# possibilidade de volta segura. 

# Ao encontar vítimas, o explorador já afere seus sinais. 

import random

from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map


class Explorer(AbstAgent):
    DIF_MAX_PADRAO = 3.0
    MARGEM = 1.0

    def __init__(self, env, config_file, resc, ordem_dirs=None, n_exp=5):
        super().__init__(env, config_file)
        self.set_state(VS.ACTIVE)
        self.resc = resc
        self.x = 0                  # posição relativa à base
        self.y = 0
        self.map = Map()           
        self.victims = {}           

        if ordem_dirs is not None:
            self.ordem = list(ordem_dirs)
        else:
            self.ordem = self._ordem_coordenada(n_exp)

        # Gerador aleatório próprio (semente = número do explorador): reproduzível
        try:
            semente = int(self.NAME.split("_")[-1])
        except ValueError:
            semente = 0
        self.rng = random.Random(semente)

        # Estruturas do online DFS
        self.nao_tentadas = {}      # (x,y) -> lista de direções CLEAR ainda não tentadas
        self.pilha = []             # [(dx, dy, custo_do_passo_de_volta), ...]
        self.custo_volta = 0.0      # soma dos custos da pilha = custo exato para voltar à base

        self.dif_max = self.DIF_MAX_PADRAO
        self.dif_base_medida = False   # a dificuldade da base só é conhecida ao voltar a ela
        self.terminou = False

        # Explroação da base
        seq_base = self.check_for_victim()
        if seq_base != VS.NO_VICTIM:
            vs = self.read_vital_signals()
            if isinstance(vs, list) and vs:
                self.victims[seq_base] = ((0, 0), vs)
        obst = self.check_walls_and_lim()
        self.map.add((0, 0), 1.0, seq_base, obst)
        self.nao_tentadas[(0, 0)] = self._direcoes_livres(obst)


    def _ordem_coordenada(self, n_exp):
        try:
            i = int(self.NAME.split("_")[-1]) - 1
        except ValueError:
            i = 0
        inicio = round(i * 8 / n_exp) % 8
        return [(inicio + j) % 8 for j in range(8)]

    def _direcoes_livres(self, obst):
        # Direções livres da célula atual, em ordem embaralhada (gerador próprio)
        livres = [d for d in self.ordem if obst[d] == VS.CLEAR]
        self.rng.shuffle(livres)
        return livres


    def _custo_base(self, dx, dy):
        return self.COST_DIAG if (dx != 0 and dy != 0) else self.COST_LINE

    def _dif(self, coord):
        if coord == (0, 0) and not self.dif_base_medida:
            return self.dif_max
        return self.map.get(coord)[0]

    def _pode_avancar(self, dx, dy):
        base = self._custo_base(dx, dy)
        necessario = (base * self.dif_max
                      + self.COST_READ
                      + base * self._dif((self.x, self.y))
                      + self.custo_volta
                      + self.MARGEM)
        return necessario <= self.get_rtime()

    def _escolher_direcao(self):

        lista = self.nao_tentadas[(self.x, self.y)]
        i = 0
        while i < len(lista):
            dx, dy = AbstAgent.AC_INCR[lista[i]]
            if self.map.in_map((self.x + dx, self.y + dy)):
                lista.pop(i)
                continue
            if self._pode_avancar(dx, dy):
                return lista.pop(i)
            i += 1                   
        return None

    def _avancar(self, d):
        """Passo para frente (DFS) na direção d."""
        dx, dy = AbstAgent.AC_INCR[d]
        anterior = (self.x, self.y)

        rtime_bef = self.get_rtime()
        result = self.walk(dx, dy)
        rtime_aft = self.get_rtime()

        if result == VS.BUMPED:
            self.map.add((self.x + dx, self.y + dy), VS.OBST_WALL, VS.NO_VICTIM,
                         [VS.UNK] * 8)
            return

        if result != VS.EXECUTED:
            return 

        # Passo de volta (nova -> anterior) entra na célula anterior
        custo_retorno = self._custo_base(dx, dy) * self._dif(anterior)
        self.pilha.append((dx, dy, custo_retorno))
        self.custo_volta += custo_retorno

        self.x += dx
        self.y += dy

        # Dificuldade da célula nova = tempo gasto / custo base
        dificuldade = (rtime_bef - rtime_aft) / self._custo_base(dx, dy)
        self.dif_max = max(self.dif_max, dificuldade)

        # Lê os sinais vitais, só acontece na 1ª visita à célula
        seq = self.check_for_victim()
        if seq != VS.NO_VICTIM:
            vs = self.read_vital_signals()
            if isinstance(vs, list) and vs:
                self.victims[seq] = ((self.x, self.y), vs)

        obst = self.check_walls_and_lim()
        self.map.add((self.x, self.y), dificuldade, seq, obst)
        self.nao_tentadas[(self.x, self.y)] = self._direcoes_livres(obst)

    def _recuar(self):
        # Backtrack: desfaz o último passo da pilha (anda em direção à base)
        dx, dy, custo = self.pilha.pop()
        self.custo_volta -= custo

        rtime_bef = self.get_rtime()
        result = self.walk(-dx, -dy)
        rtime_aft = self.get_rtime()

        if result != VS.EXECUTED:
            print(f"{self.NAME}: falha no backtrack para ({self.x - dx}, {self.y - dy}), "
                  f"resultado {result}, rtime {self.get_rtime():.2f}")
            return

        self.x -= dx
        self.y -= dy

        # Mede a dificuldade da base
        if (self.x, self.y) == (0, 0) and not self.dif_base_medida:
            dif = (rtime_bef - rtime_aft) / self._custo_base(dx, dy)
            _, seq, acts = self.map.get((0, 0))
            self.map.add((0, 0), dif, seq, acts)
            self.dif_base_medida = True

    def _finalizar(self):
        print(f"{self.NAME}: fim da exploração na base | células={len(self.map.map_data)} "
              f"vítimas={len(self.victims)} rtime={self.get_rtime():.2f}/{self.TLIM:.0f}")
        self.terminou = True
        self.resc.merge_maps(self.NAME, self.map, self.victims)

    def deliberate(self) -> bool:
        """Um passo por ciclo: avança (DFS) se couber no tempo; senão recua.
        Termina quando está na base e não há mais nada que caiba."""
        if self.terminou:
            return False

        d = self._escolher_direcao()
        if d is not None:
            self._avancar(d)
            return True

        if self.pilha:
            self._recuar()
            return True

        # Pilha vazia e nada a avançar: estamos na base
        self._finalizar()
        return False