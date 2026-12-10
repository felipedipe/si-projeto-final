# EXPLORER AGENT — Online DFS
# Base: esqueleto do Prof. Tacla (UTFPR); Frente A do projeto final de SI.
#
# Estratégia (A1):
#   - Online DFS: em cada célula, guarda as direções ainda não tentadas
#     (só as CLEAR, segundo check_walls_and_lim). A cada ciclo, avança pela
#     primeira direção que leva a uma célula ainda NÃO visitada; se não houver
#     nenhuma, faz backtrack desempilhando o último passo.
#   - A pilha de passos é, ao mesmo tempo, o caminho de volta à base. Como as
#     dificuldades das células já visitadas são conhecidas, o custo de voltar
#     (custo_volta) é calculado de forma EXATA e atualizado a cada passo.
#   - Volta segura: só avança se, no pior caso, ainda der para voltar à base.
#     Backtrack anda sempre na direção da base, então nunca piora a situação.
#     Resultado: o agente explora enquanto dá e termina sozinho na base.
#
# Coordenação (A2):
#   - Os exploradores não se comunicam durante a exploração (só entregam o
#     mapa ao SOC_1 no fim). Com a mesma ordem de direções, fariam o mesmo
#     caminho. Por isso, em cada célula nova, as direções livres são
#     EMBARALHADAS com um gerador aleatório próprio de cada explorador
#     (semente = número do explorador -> resultado reproduzível).
#   - Efeito: o caminho deixa de ser em "corredores" retos e cobre melhor o
#     entorno de onde o explorador está; os 5 seguem caminhos diferentes.

import random

from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map


class Explorer(AbstAgent):
    # Dificuldade máxima assumida para uma célula ainda desconhecida.
    # No 75x75 as dificuldades estão em ]0, 3]; se aparecer algo maior,
    # self.dif_max é atualizado com o maior valor visto.
    DIF_MAX_PADRAO = 3.0
    # Folga de segurança (unidades de tempo) para erros de arredondamento.
    MARGEM = 1.0

    def __init__(self, env, config_file, resc, ordem_dirs=None, n_exp=5):
        """
        @param env: referência ao ambiente
        @param config_file: caminho do arquivo de configuração do explorador
        @param resc: socorrista mestre (SOC_1), que recebe o mapa no fim
        @param ordem_dirs: ordem em que as 8 direções são tentadas
                           (índices de AC_INCR: 0=cima, 1=cima-dir, ..., 7=cima-esq).
                           Se None, é calculada pela coordenação (A2).
        @param n_exp: número total de exploradores (para espaçar as ordens)
        """
        super().__init__(env, config_file)
        self.set_state(VS.ACTIVE)
        self.resc = resc
        self.x = 0                  # posição relativa à base
        self.y = 0
        self.map = Map()            # Contrato 1: map_data[(x,y)] = (dif, seq, actions_res)
        self.victims = {}           # Contrato 1: {seq: ((x,y), [vid, idade, ...])}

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

        # A base entra no mapa (dificuldade 1.0 provisória, corrigida quando medida).
        # Teste cego: se houver vítima na própria base, também é lida (A3).
        seq_base = self.check_for_victim()
        if seq_base != VS.NO_VICTIM:
            vs = self.read_vital_signals()
            if isinstance(vs, list) and vs:
                self.victims[seq_base] = ((0, 0), vs)
        obst = self.check_walls_and_lim()
        self.map.add((0, 0), 1.0, seq_base, obst)
        self.nao_tentadas[(0, 0)] = self._direcoes_livres(obst)

    # ------------------------------------------------------------------ #
    # Coordenação (A2)
    # ------------------------------------------------------------------ #
    def _ordem_coordenada(self, n_exp):
        """Cada explorador começa o DFS por uma direção diferente, espaçadas
        o mais uniformemente possível entre as 8 (360°/n_exp), e varre as
        demais no sentido horário. Com 5 exploradores: começam em
        0 (cima), 2 (direita), 3 (baixo-dir), 5 (baixo-esq), 6 (esquerda).
        Não depende do tamanho do mapa nem da posição da base."""
        try:
            i = int(self.NAME.split("_")[-1]) - 1      # EXP_1 -> 0, ..., EXP_5 -> 4
        except ValueError:
            i = 0
        inicio = round(i * 8 / n_exp) % 8
        return [(inicio + j) % 8 for j in range(8)]

    def _direcoes_livres(self, obst):
        """Direções CLEAR da célula atual, em ordem embaralhada (gerador próprio)."""
        livres = [d for d in self.ordem if obst[d] == VS.CLEAR]
        self.rng.shuffle(livres)
        return livres

    # ------------------------------------------------------------------ #
    # Auxiliares
    # ------------------------------------------------------------------ #
    def _custo_base(self, dx, dy):
        """Custo base de um passo: COST_LINE (reto) ou COST_DIAG (diagonal)."""
        return self.COST_DIAG if (dx != 0 and dy != 0) else self.COST_LINE

    def _dif(self, coord):
        """Dificuldade conhecida de uma célula do mapa (pessimista para a base
        enquanto ela não foi medida)."""
        if coord == (0, 0) and not self.dif_base_medida:
            return self.dif_max
        return self.map.get(coord)[0]

    def _pode_avancar(self, dx, dy):
        """Pior caso para dar um passo novo e ainda conseguir voltar:
           entrar na célula nova (dificuldade desconhecida -> dif_max)
         + ler sinais vitais (se houver vítima)
         + voltar 1 passo para a célula atual
         + voltar da célula atual até a base (custo_volta, exato)
         + margem."""
        base = self._custo_base(dx, dy)
        necessario = (base * self.dif_max
                      + self.COST_READ
                      + base * self._dif((self.x, self.y))
                      + self.custo_volta
                      + self.MARGEM)
        return necessario <= self.get_rtime()

    def _escolher_direcao(self):
        """Primeira direção não tentada da célula atual que leva a uma célula
        não visitada e que cabe no tempo. Remove as que já não servem."""
        lista = self.nao_tentadas[(self.x, self.y)]
        i = 0
        while i < len(lista):
            dx, dy = AbstAgent.AC_INCR[lista[i]]
            if self.map.in_map((self.x + dx, self.y + dy)):
                lista.pop(i)            # já visitada (por este explorador): descarta
                continue
            if self._pode_avancar(dx, dy):
                return lista.pop(i)
            i += 1                      # não cabe no tempo agora; mantém e tenta a próxima
        return None

    # ------------------------------------------------------------------ #
    # Ações
    # ------------------------------------------------------------------ #
    def _avancar(self, d):
        """Passo para frente (DFS) na direção d."""
        dx, dy = AbstAgent.AC_INCR[d]
        anterior = (self.x, self.y)

        rtime_bef = self.get_rtime()
        result = self.walk(dx, dy)
        rtime_aft = self.get_rtime()

        if result == VS.BUMPED:
            # Não deveria acontecer (só tentamos direções CLEAR); registra a parede.
            self.map.add((self.x + dx, self.y + dy), VS.OBST_WALL, VS.NO_VICTIM,
                         [VS.UNK] * 8)
            return

        if result != VS.EXECUTED:
            return  # TIME_EXCEEDED: o ambiente vai marcar o agente como morto

        # Passo de volta (nova -> anterior) entra na célula anterior
        custo_retorno = self._custo_base(dx, dy) * self._dif(anterior)
        self.pilha.append((dx, dy, custo_retorno))
        self.custo_volta += custo_retorno

        self.x += dx
        self.y += dy

        # Dificuldade da célula nova = tempo gasto / custo base
        dificuldade = (rtime_bef - rtime_aft) / self._custo_base(dx, dy)
        self.dif_max = max(self.dif_max, dificuldade)

        # Vítima? (A3) Lê os sinais vitais — só acontece na 1ª visita à célula
        seq = self.check_for_victim()
        if seq != VS.NO_VICTIM:
            vs = self.read_vital_signals()
            if isinstance(vs, list) and vs:
                self.victims[seq] = ((self.x, self.y), vs)

        obst = self.check_walls_and_lim()
        self.map.add((self.x, self.y), dificuldade, seq, obst)
        self.nao_tentadas[(self.x, self.y)] = self._direcoes_livres(obst)

    def _recuar(self):
        """Backtrack: desfaz o último passo da pilha (anda em direção à base)."""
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

        # Ao chegar na base pela 1ª vez, mede a sua dificuldade real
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

    # ------------------------------------------------------------------ #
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