## AGENTE SOCORRISTA
### Base: Tacla (UTFPR) - VictimSim3
### Frente C:
###   C2 - o SOC_1 (mestre) junta os mapas dos exploradores, chama o planejar() e
###        envia a cada socorrista a sua rota;
###   C3 - cada socorrista transforma a rota em passos de A* e só vai até uma vítima
###        se ainda der tempo de voltar à base antes do TLIM;
###   C4 - ao terminar, grava a sua linha da Tabela 1 do relatório.

import csv
import math
import os
import statistics
import traceback

from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map
from pipeline.astar import (astar, custos_para, dificuldade_maxima,
                            dificuldade_minima, heuristica)

# Contrato 2 (Frente B). Se o módulo não puder ser importado, o SOC_1 usa rotas_fake().
try:
    from pipeline.planejador import planejar
except ImportError:
    planejar = None

BASE = (0, 0)
IDADE_MAX_CRIANCA = 12     # regra do enunciado: idade <= 12 só pode ser socorrida...
SOCS_CRIANCAS = (1, 2)     # ...pelos socorristas 1 e 2
FOLGA = 1.0                # margem de tempo no teste "dá para ir até a vítima e voltar?"
                           # (cobre arredondamento de float na dificuldade medida)
PULAR_SE_NAO_COUBER = True # True: a vítima que não cabe é pulada e as seguintes da rota
                           # continuam sendo testadas (pega vítimas mais próximas que vêm depois);
                           # False: para no primeiro "não cabe" e volta à base
PASTA_SAIDA = "saida"
TRI_NOMES = ("VD", "AM", "VM", "PR")   # tri 0..3 = verde, amarelo, vermelho, preto


def _idade(vs):
    """idade = vs[1]; None se os sinais vitais não foram lidos."""
    if isinstance(vs, (list, tuple)) and len(vs) > 1:
        return vs[1]
    return None


def _pode_socorrer(num_soc, idade):
    """Regra do enunciado. Idade desconhecida é tratada como criança (lado seguro)."""
    return num_soc in SOCS_CRIANCAS or (idade is not None and idade > IDADE_MAX_CRIANCA)


def rotas_fake(victims, n_soc):
    """Rota de reserva, usada só se o planejar() não existir, falhar ou devolver rotas vazias
    (também serviu para testar o socorro antes de a Frente B ficar pronta).
    Distribui as vítimas da mais próxima à mais distante da base, cada uma para o socorrista
    permitido com menos vítimas; depois ordena cada rota por vizinho mais próximo."""
    rotas = {i: [] for i in range(1, n_soc + 1)}
    for seq in sorted(victims, key=lambda s: math.hypot(*victims[s][0])):
        permitidos = [i for i in rotas if _pode_socorrer(i, _idade(victims[seq][1]))]
        i = min(permitidos, key=lambda k: len(rotas[k]))
        rotas[i].append(seq)

    # vizinho mais próximo: a partir da base, sempre a vítima ainda não visitada mais perto
    for i, rota in rotas.items():
        ordenada, atual, resto = [], BASE, list(rota)
        while resto:
            prox = min(resto, key=lambda s: math.dist(atual, victims[s][0]))
            resto.remove(prox)
            ordenada.append(prox)
            atual = victims[prox][0]
        rotas[i] = ordenada
    return rotas


class Rescuer(AbstAgent):
    def __init__(self, env, config_file):
        """
        @param env: referência ao ambiente (Env)
        @param config_file: caminho do arquivo de configuração do agente (soc_i.txt)"""

        super().__init__(env, config_file)

        self.map = Map()            # só o SOC_1 (mestre) junta os mapas
        self.victims = {}           # vítimas encontradas: seq -> ((x, y), vs)
        self.plan = []              # ações planejadas: (dx, dy, tem_vitima, seq)
        self.x = 0                  # posição atual na execução do plano
        self.y = 0
        self.explorers_remaining = {f"EXP_{i}" for i in range(1, 6)}  # recalculado em set_rescuers
        self.rescuers = []          # todos os socorristas (índice na lista + 1 = número do SOC)

        self.num = None             # número deste socorrista (1..5)
        self.mapa = None            # mapa usado no A* (cópia do mapa mesclado)
        self.info = {}              # seq -> {"tri", "sobr", "idade"} previstos (Contrato 2)
        self.dmin = 0.0             # dificuldade mínima conhecida (para a heurística)
        self.planejadas = []        # seqs que entraram no plano
        self.salvas = []            # seqs efetivamente socorridas (first_aid == True)
        self.custo_astar = 0.0      # soma dos custos A* do trajeto planejado (ida + volta)
        self.tabela_gravada = False # garante que a Tabela 1 é gravada uma vez só

        # Fica IDLE até receber a rota (do_rescue o coloca em ACTIVE)
        self.set_state(VS.IDLE)

    def set_rescuers(self, rescuers_lst):
        """Recebe a lista de todos os socorristas (chamado pelo main.py)."""
        self.rescuers = rescuers_lst
        # o SOC_1 espera um mapa de cada explorador; supõe nº de exploradores = nº de socorristas
        # (5 e 5 no projeto), assim não fica esperando para sempre se a config tiver outro número
        self.explorers_remaining = {f"EXP_{i}" for i in range(1, len(rescuers_lst) + 1)}

    # ================================================================== C2: SOC_1 mestre

    def merge_maps(self, exp_name, map, victims):
        """Chamado por cada explorador ao voltar à base, com o seu mapa e as vítimas
        (Contrato 1). Quando todos chegaram, o SOC_1 chama o planejar() (Contrato 2) e
        envia a cada SOC_i a sua rota."""

        # célula já recebida de outro explorador é mantida (as medições são as mesmas)
        for coord, cell_data in map.map_data.items():
            if not self.map.in_map(coord):
                difficulty, victim_seq, actions_res = cell_data
                self.map.add(coord, difficulty, victim_seq, actions_res)
        print(f"{self.NAME}: Map received from explorer {exp_name}")

        self.victims.update(victims)
        self.explorers_remaining.discard(exp_name)
        if self.explorers_remaining:
            print(f"{self.NAME}: Waiting for remaining explorers... {self.explorers_remaining}")
            return

        self.map.draw()             # imprime o mapa mesclado no terminal (código original)
        print(f"{self.NAME}: mapa mesclado com {len(self.map.map_data)} células e "
              f"{len(self.victims)} vítimas")

        rotas, info = self._planejar_rotas()
        mapa_soc = self._mapa_para_socorro()
        # rotas[i] é a rota do SOC_i; todos recebem o mesmo mapa e as mesmas previsões
        for i, soc in enumerate(self.rescuers, start=1):
            soc.do_rescue(mapa_soc, rotas.get(i, []), info, self.victims)

    def _planejar_rotas(self):
        """Chama o pipeline da Frente B. Se ele não existir, levantar exceção ou devolver
        rotas vazias, avisa no log e usa rotas_fake() para o socorro não ficar parado."""
        rotas, info = {}, {}
        if planejar is None:
            print(f"{self.NAME}: !!! pipeline.planejador não encontrado")
        else:
            try:
                rotas, info = planejar(self.map, self.victims, n_soc=len(self.rescuers),
                                       pasta_saida=PASTA_SAIDA)
            except Exception:
                traceback.print_exc()
                print(f"{self.NAME}: !!! planejar() falhou")
        rotas, info = rotas or {}, info or {}

        if self.victims and not any(rotas.values()):
            print(f"{self.NAME}: !!! ======================================================")
            print(f"{self.NAME}: !!! USANDO ROTA FAKE DE TESTE (planejar vazio/ausente)")
            print(f"{self.NAME}: !!! ======================================================")
            rotas = rotas_fake(self.victims, len(self.rescuers))
        return rotas, info

    def _mapa_para_socorro(self):
        """Cópia do mapa mesclado com a BASE na maior dificuldade conhecida.
        Motivo: o explorador nasce na base e grava 1,0 para ela; só mede o valor real
        quando volta. Se o mapa chegar com o valor não medido, o último passo da volta
        pode custar mais que o previsto e o socorrista morreria na porta da base.
        Com a pior dificuldade, o A* nunca subestima a chegada à base (lado seguro);
        o preço é chegar com um pouco de tempo sobrando.
        É uma cópia para não alterar o mapa do SOC_1 que vai para o planejar()."""
        mapa = Map()
        mapa.map_data = dict(self.map.map_data)
        if BASE in mapa.map_data:
            dif, seq, acoes = mapa.map_data[BASE]
            mapa.map_data[BASE] = (max(dif, dificuldade_maxima(mapa)), seq, acoes)
        return mapa

    # ================================================================== C3: plano do socorro

    def do_rescue(self, mapa, rota, info, victims):
        """Percorre a rota na ordem recebida, simulando o tempo, e monta self.plan
        (o plano é feito todo aqui; o deliberate só executa). Para cada vítima, só vai se
              custo(atual -> vítima) + FIRST_AID + custo(vítima -> base) + FOLGA <= tempo restante
        No fim, sempre planeja a volta à base pelo A*.
        Invariante: depois de cada vítima aceita, o tempo restante ainda cobre a volta.
        Por isso o socorrista nunca morre fora da base, mesmo na config restrita."""
        self.set_state(VS.ACTIVE)
        self.mapa, self.info = mapa, info
        self.num = self.rescuers.index(self) + 1
        cl, cd, fa = self.COST_LINE, self.COST_DIAG, self.COST_FIRST_AID
        self.dmin = dificuldade_minima(mapa)

        # custo exato (o mesmo do A*) de qualquer célula até a base, calculado uma vez
        volta = custos_para(mapa, BASE, cl, cd)

        tempo = self.TLIM          # tempo restante simulado
        atual = BASE               # posição simulada (onde o socorrista estará)
        self.plan, self.planejadas, self.custo_astar = [], [], 0.0
        pulos = 0                  # vítimas descartadas por falta de tempo (vai para o log)
        vistos = set()             # proteção contra seq repetida na rota

        for seq in rota:
            if seq in vistos or seq not in victims:
                continue
            vistos.add(seq)
            pos = tuple(victims[seq][0])

            if not _pode_socorrer(self.num, _idade(victims[seq][1])):
                print(f"{self.NAME}: !!! vítima {seq} tem <= {IDADE_MAX_CRIANCA} anos; ignorada")
                continue
            if pos not in volta:
                print(f"{self.NAME}: vítima {seq} em {pos} sem caminho conhecido até a base; ignorada")
                continue

            # limite inferior barato: se nem a heurística cabe, o A* também não cabe
            if heuristica(atual, pos, cl, cd, self.dmin) + fa + volta[pos] + FOLGA > tempo:
                pulos += 1
                if PULAR_SE_NAO_COUBER:
                    continue
                break

            passos, ida = astar(mapa, atual, pos, cl, cd, self.dmin)
            if passos is None:     # sem caminho conhecido entre a posição atual e a vítima
                continue
            if ida + fa + volta[pos] + FOLGA > tempo:
                pulos += 1
                if PULAR_SE_NAO_COUBER:
                    continue
                break

            # cabe: a vítima entra no plano e a posição simulada passa a ser ela
            self._adiciona_passos(passos, seq)
            tempo -= ida + fa
            self.custo_astar += ida
            atual = pos
            self.planejadas.append(seq)

        # volta à base pelo A* (cabe por causa do invariante acima)
        passos, custo = astar(mapa, atual, BASE, cl, cd, self.dmin)
        if passos is None:
            passos, custo = [], 0.0
            print(f"{self.NAME}: !!! sem caminho de volta de {atual} (não deveria acontecer)")
        self._adiciona_passos(passos, None)
        self.custo_astar += custo
        tempo -= custo

        print(f"{self.NAME}: rota com {len(rota)} vítimas, planejadas {len(self.planejadas)}, "
              f"puladas por tempo {pulos}; custo A* {self.custo_astar:.1f}; "
              f"tempo previsto ao chegar na base {tempo:.1f} de {self.TLIM:.0f}")

    def _adiciona_passos(self, passos, seq):
        """Põe os passos no plano, cada um como (dx, dy, tem_vitima, seq).
        Se seq não é None, o último passo marca a vítima para receber first_aid.
        Vítima na mesma célula (passos vazios): ação (0, 0) = só first_aid, sem andar
        (walk(0, 0) gastaria tempo à toa)."""
        if seq is not None and not passos:
            self.plan.append((0, 0, True, seq))
            return
        for k, (dx, dy) in enumerate(passos):
            ultimo = (k == len(passos) - 1)
            self.plan.append((dx, dy, ultimo and seq is not None, seq if ultimo else None))

    def _replanejar_volta(self):
        """Se um passo falhar (o mapa estava errado), o resto do plano não vale mais,
        porque os passos são relativos. Descarta tudo e planeja a volta pelo A*
        a partir da posição atual."""
        passos, _ = astar(self.mapa, (self.x, self.y), BASE,
                          self.COST_LINE, self.COST_DIAG, self.dmin)
        self.plan = []
        if passos is None:
            print(f"{self.NAME}: !!! sem caminho de volta a partir de ({self.x}, {self.y})")
            return
        self._adiciona_passos(passos, None)

    # ================================================================== execução

    def deliberate(self) -> bool:
        """Chamado pelo simulador a cada ciclo: executa UMA ação do plano.
        Retorna False quando o plano acabou; o plano sempre termina na base, então o
        simulador encerra o agente como ENDED (e não DEAD)."""
        if not self.plan:
            self._grava_tabela1()
            print(f"{self.NAME} has finished the plan: {len(self.salvas)} vítimas salvas, "
                  f"rtime {self.get_rtime():.2f}")
            return False

        dx, dy, tem_vitima, seq = self.plan.pop(0)

        if dx != 0 or dy != 0:
            walked = self.walk(dx, dy)
            if walked != VS.EXECUTED:
                print(f"{self.NAME} Plan fail - walk ({dx}, {dy}) from ({self.x}, {self.y}) "
                      f"returned {walked}; replanning return to base")
                self._replanejar_volta()
                return True
            self.x += dx
            self.y += dy

        if tem_vitima:
            # first_aid devolve True, False ou VS.TIME_EXCEEDED (-2). Em Python -2 é
            # verdadeiro num if, por isso a comparação é "is True"
            rescued = self.first_aid()
            if rescued is True:
                self.salvas.append(seq)
            else:
                print(f"{self.NAME} Plan fail - first_aid returned {rescued} at ({self.x}, {self.y})")

        return True

    # ================================================================== C4: Tabela 1

    def _grava_tabela1(self):
        """Grava saida/tabela1_<config>_<SOC>.csv: uma linha = uma sequência de socorro
        da Tabela 1 do relatório (seq = número do socorrista).
        Conta só as vítimas efetivamente salvas. tri e sobr são os PREVISTOS pela T1/T2
        (info do Contrato 2), porque o agente não conhece os valores reais.
        custo_astar = custo planejado dos deslocamentos; tempo_gasto = o que o simulador
        cobrou (deslocamentos + first_aid)."""
        if self.tabela_gravada:
            return
        self.tabela_gravada = True

        cont = [0, 0, 0, 0]
        sobrs = []
        for seq in self.salvas:
            d = self.info.get(seq, {})
            if d.get("tri") in (0, 1, 2, 3):
                cont[d["tri"]] += 1
            if d.get("sobr") is not None:
                sobrs.append(float(d["sobr"]))

        linha = {
            "config": os.path.basename(os.path.normpath(self.config_folder)),
            "seq": self.num,
            "agente": self.NAME,
            **{nome: cont[t] for t, nome in enumerate(TRI_NOMES)},
            "total": len(self.salvas),
            "planejadas": len(self.planejadas),
            "custo_astar": round(self.custo_astar, 2),
            "tempo_gasto": round(self.TLIM - self.get_rtime(), 2),
            "sobr_media": round(statistics.mean(sobrs), 4) if sobrs else "",
            "sobr_desvio": round(statistics.pstdev(sobrs), 4) if sobrs else "",
        }
        os.makedirs(PASTA_SAIDA, exist_ok=True)
        # config no nome do arquivo: rodar a restrita não apaga a Tabela 1 da relaxada
        caminho = os.path.join(PASTA_SAIDA, f"tabela1_{linha['config']}_{self.NAME}.csv")
        with open(caminho, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(linha))
            w.writeheader()
            w.writerow(linha)
        print(f"{self.NAME}: Tabela 1 gravada em {caminho}")
