##  RESCUER AGENT
### Base: Tacla (UTFPR) - VictimSim3
### Frente C: C2 (SOC_1 planeja e distribui as rotas), C3 (execução do socorro com A*
### e volta à base antes do TLIM) e C4 (registro da Tabela 1).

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

# Contrato 2 (Frente B). Enquanto não existir ou for stub, o SOC_1 usa uma rota de teste.
try:
    from pipeline.planejador import planejar
except ImportError:
    planejar = None

BASE = (0, 0)
IDADE_MAX_CRIANCA = 12     # idade <= 12 -> só SOC_1 e SOC_2
SOCS_CRIANCAS = (1, 2)
FOLGA = 1.0                # folga de tempo no teste "cabe ir até a vítima e voltar?"
PULAR_SE_NAO_COUBER = True # True: vítima que não cabe é pulada e testa a próxima da rota;
                           # False: para no primeiro "não cabe" e volta (como no ROADMAP)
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
    """Rota de TESTE (só enquanto o planejar() da Frente B não está pronto):
    vítimas da mais próxima à mais distante da base, cada uma para o socorrista
    permitido com menos vítimas; depois cada rota é ordenada por vizinho mais próximo."""
    rotas = {i: [] for i in range(1, n_soc + 1)}
    for seq in sorted(victims, key=lambda s: math.hypot(*victims[s][0])):
        permitidos = [i for i in rotas if _pode_socorrer(i, _idade(victims[seq][1]))]
        i = min(permitidos, key=lambda k: len(rotas[k]))
        rotas[i].append(seq)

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
        @param env: a reference to an instance of the environment class
        @param config_file: the absolute path to the agent's config file"""

        super().__init__(env, config_file)

        self.map = Map()            # só o SOC_1 (mestre) junta os mapas
        self.victims = {}           # vítimas encontradas: seq -> ((x, y), vs)
        self.plan = []              # ações planejadas: (dx, dy, tem_vitima, seq)
        self.x = 0                  # posição atual na execução do plano
        self.y = 0
        self.explorers_remaining = {f"EXP_{i}" for i in range(1, 6)}
        self.rescuers = []          # todos os socorristas (o índice + 1 é o número do SOC)

        self.num = None             # número deste socorrista (1..5)
        self.mapa = None            # mapa usado no A* (cópia do mapa mesclado)
        self.info = {}              # seq -> {"tri", "sobr", "idade"} previstos (Contrato 2)
        self.dmin = 0.0             # dificuldade mínima conhecida (para a heurística)
        self.planejadas = []        # seqs que entraram no plano
        self.salvas = []            # seqs efetivamente socorridas (first_aid == True)
        self.custo_astar = 0.0      # soma dos custos A* do trajeto planejado
        self.tabela_gravada = False

        # Fica IDLE até receber a rota (do_rescue o coloca em ACTIVE)
        self.set_state(VS.IDLE)

    def set_rescuers(self, rescuers_lst):
        """ each rescuer has the reference to the others"""
        self.rescuers = rescuers_lst
        # nº de exploradores = nº de socorristas (main.py cria os dois no mesmo laço)
        self.explorers_remaining = {f"EXP_{i}" for i in range(1, len(rescuers_lst) + 1)}

    # ================================================================== C2: SOC_1 mestre

    def merge_maps(self, exp_name, map, victims):
        """Cada explorador manda o seu mapa e as vítimas (Contrato 1). Quando os 5
        chegaram, o SOC_1 chama o planejar() (Contrato 2) e envia a cada SOC_i a sua rota."""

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

        self.map.draw()
        print(f"{self.NAME}: mapa mesclado com {len(self.map.map_data)} células e "
              f"{len(self.victims)} vítimas")

        rotas, info = self._planejar_rotas()
        mapa_soc = self._mapa_para_socorro()
        for i, soc in enumerate(self.rescuers, start=1):
            soc.do_rescue(mapa_soc, rotas.get(i, []), info, self.victims)

    def _planejar_rotas(self):
        """Chama o pipeline da Frente B; se não existir, falhar ou vier vazio, usa rota fake."""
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
        """Cópia do mapa mesclado com a BASE na dificuldade máxima conhecida.
        Motivo: o explorador grava a base com dificuldade 1 sem medir (ele nasce lá).
        Se a real for maior, o último passo da volta custaria mais que o previsto.
        Usando a pior dificuldade, o A* nunca subestima a volta (lado seguro)."""
        mapa = Map()
        mapa.map_data = dict(self.map.map_data)
        if BASE in mapa.map_data:
            dif, seq, acoes = mapa.map_data[BASE]
            mapa.map_data[BASE] = (max(dif, dificuldade_maxima(mapa)), seq, acoes)
        return mapa

    # ================================================================== C3: plano do socorro

    def do_rescue(self, mapa, rota, info, victims):
        """Simula a rota (ordenada) e monta self.plan. Para cada vítima, só vai se
              custo(atual -> vítima) + FIRST_AID + custo(vítima -> base) + FOLGA <= tempo restante.
        No fim, sempre planeja a volta à base pelo A*.
        Invariante: em todo momento do plano, sobra tempo para voltar à base."""
        self.set_state(VS.ACTIVE)
        self.mapa, self.info = mapa, info
        self.num = self.rescuers.index(self) + 1
        cl, cd, fa = self.COST_LINE, self.COST_DIAG, self.COST_FIRST_AID
        self.dmin = dificuldade_minima(mapa)

        # custo exato (o mesmo do A*) de qualquer célula até a base, calculado uma vez
        volta = custos_para(mapa, BASE, cl, cd)

        tempo = self.TLIM          # tempo restante simulado
        atual = BASE
        self.plan, self.planejadas, self.custo_astar = [], [], 0.0
        pulos = 0
        vistos = set()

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
            if passos is None:
                continue
            if ida + fa + volta[pos] + FOLGA > tempo:
                pulos += 1
                if PULAR_SE_NAO_COUBER:
                    continue
                break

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
        """Põe os passos no plano; se seq não é None, o último passo socorre a vítima.
        Vítima na mesma célula (passos vazios): ação (0, 0) = só first_aid, sem andar."""
        if seq is not None and not passos:
            self.plan.append((0, 0, True, seq))
            return
        for k, (dx, dy) in enumerate(passos):
            ultimo = (k == len(passos) - 1)
            self.plan.append((dx, dy, ultimo and seq is not None, seq if ultimo else None))

    def _replanejar_volta(self):
        """Se um passo falhar (mapa errado), descarta o resto do plano e volta à base."""
        passos, _ = astar(self.mapa, (self.x, self.y), BASE,
                          self.COST_LINE, self.COST_DIAG, self.dmin)
        self.plan = []
        if passos is None:
            print(f"{self.NAME}: !!! sem caminho de volta a partir de ({self.x}, {self.y})")
            return
        self._adiciona_passos(passos, None)

    # ================================================================== execução

    def deliberate(self) -> bool:
        """Executa UMA ação do plano por ciclo. False quando o plano acabou (já na base)."""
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
            rescued = self.first_aid()   # True | False | VS.TIME_EXCEEDED (-2, que é "truthy")
            if rescued is True:
                self.salvas.append(seq)
            else:
                print(f"{self.NAME} Plan fail - first_aid returned {rescued} at ({self.x}, {self.y})")

        return True

    # ================================================================== C4: Tabela 1

    def _grava_tabela1(self):
        """saida/tabela1_<SOC>.csv: uma linha = uma sequência de socorro da Tabela 1.
        tri e sobr são os PREVISTOS pela T1/T2 (info do Contrato 2), só das vítimas salvas."""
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
        # config no nome: rodar a restrita não apaga a Tabela 1 da relaxada
        caminho = os.path.join(PASTA_SAIDA, f"tabela1_{linha['config']}_{self.NAME}.csv")
        with open(caminho, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(linha))
            w.writeheader()
            w.writerow(linha)
        print(f"{self.NAME}: Tabela 1 gravada em {caminho}")
