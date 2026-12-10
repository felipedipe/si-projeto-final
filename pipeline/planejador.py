"""
B6 — Planejamento do SOC_1 (Contrato 2 do ROADMAP): junta B2 a B5.

    planejar(mapa, vitimas, n_soc=5, pasta_saida="saida") -> (rotas, info)
      rotas = {1: [seq, ...], ..., n_soc: [...]}   ordem de socorro; chave i = SOC_i
      info  = {seq: {"tri": int, "sobr": float, "idade": int}}   previstos pela T1/T2

Etapas:
  1) classificacao.prever   -> tri (T1, Nemetz) e sobr (T2, Felipe) de cada vítima
  2) clustering.agrupar     -> clusters (T3, Murilo): crianças e adultos separados, K-Means (x, y, sobr)
  3) atribuicao.atribuir    -> clusters -> socorristas (Murilo); idade <= 12 só nos SOC 1 e 2
  4) sequenciamento         -> ordem dentro da rota (T4, Murilo): AG + 2-opt
  5) grava pasta_saida/cluster_i.txt (um seq por linha, na ordem de socorro; formato da T4)
     e pasta_saida/planejamento.csv (uma linha por vítima, útil para a Tabela 1 e o relatório)

`mapa` não é usado aqui (a T4 usa distância euclidiana); fica no contrato para uso futuro.

Teste sozinho (na raiz do repositório):
    python -m pipeline.planejador
    python -m pipeline.planejador --env 94x94_408v --vict 408v
"""
import os
import time

import numpy as np

from pipeline.atribuicao import IDADE_CRIANCA, atribuir
from pipeline.classificacao import prever
from pipeline.clustering import agrupar
from pipeline.sequenciamento import distancia_rota, sequenciar_socorrista

SOC_CRIANCAS = (1, 2)


def planejar(mapa, vitimas, n_soc=5, pasta_saida="saida"):
    t0 = time.time()
    rotas = {s: [] for s in range(1, n_soc + 1)}
    info = {}
    os.makedirs(pasta_saida, exist_ok=True)
    for f in os.listdir(pasta_saida):                       # limpa rodadas anteriores
        if f.startswith("cluster_") and f.endswith(".txt"):
            os.remove(os.path.join(pasta_saida, f))

    if vitimas:
        df = prever(vitimas)                                                  # T1 + T2
        df, tabela_k = agrupar(df, n_soc=n_soc, soc_criancas=SOC_CRIANCAS)    # T3
        ordem_clusters, _ = atribuir(df, n_soc=n_soc, soc_criancas=SOC_CRIANCAS)
        for s, clusters in ordem_clusters.items():                            # T4
            rotas[s] = sequenciar_socorrista(df, clusters)

        info = {int(r.seq): {"tri": int(r.tri), "sobr": float(r.sobr), "idade": int(r.idade)}
                for r in df.itertuples()}

        # ---- verificações do contrato
        todas = [q for rota in rotas.values() for q in rota]
        assert sorted(todas) == sorted(info), "vítima fora das rotas ou em duas rotas"
        for s, rota in rotas.items():
            if s not in SOC_CRIANCAS:
                assert all(info[q]["idade"] > IDADE_CRIANCA for q in rota), \
                    f"SOC_{s} recebeu vítima com idade <= {IDADE_CRIANCA}"

        # ---- planejamento.csv: uma linha por vítima
        dono = {q: (s, k) for s, rota in rotas.items() for k, q in enumerate(rota, 1)}
        df["soc"] = df["seq"].map(lambda q: dono[q][0])
        df["ordem"] = df["seq"].map(lambda q: dono[q][1])
        df.sort_values(["soc", "ordem"]).to_csv(os.path.join(pasta_saida, "planejamento.csv"),
                                                index=False)
        print(f"PIPELINE: K escolhido = {int(tabela_k.loc[tabela_k['escolhido'], 'K'].iloc[0])} "
              f"clusters ({len(df)} vítimas)")

    for s, rota in rotas.items():                            # formato da T4: um seq por linha
        with open(os.path.join(pasta_saida, f"cluster_{s}.txt"), "w") as f:
            f.writelines(f"{q}\n" for q in rota)

    print(f"PIPELINE: planejamento em {time.time() - t0:.1f} s -> "
          + ", ".join(f"SOC_{s}: {len(r)}" for s, r in rotas.items()))
    return rotas, info


# ------------------------------------------------------------------ teste sozinho

def _carregar_teste(env, vict):
    """Usa o mapa-oráculo se ele já existir na main; senão monta só as vítimas (mapa = None)."""
    try:
        from ferramentas.mapa_oraculo import mapa_oraculo   # Etapa 0 (Felipe)
        return mapa_oraculo(env, vict)
    except ImportError:
        from pipeline.classificacao import vitimas_do_ambiente
        print("(mapa-oráculo ainda não existe: testando só com as vítimas, mapa = None)")
        return None, vitimas_do_ambiente(env, vict)[0]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="75x75_410v")
    ap.add_argument("--vict", default="410v")
    ap.add_argument("--saida", default="saida")
    a = ap.parse_args()

    mapa, vitimas = _carregar_teste(a.env, a.vict)
    rotas, info = planejar(mapa, vitimas, pasta_saida=a.saida)

    import pandas as pd
    df = pd.DataFrame([{"seq": q, "x": vitimas[q][0][0], "y": vitimas[q][0][1]} for q in info])
    print(f"\n{'SOC':<6}{'VD':>4}{'AM':>4}{'VM':>4}{'PR':>4}{'Total':>7}{'Dist.eucl.':>12}"
          f"{'sobr μ':>9}{'sobr σ':>9}  primeiras 5 (tri)")
    for s, rota in rotas.items():
        tri = [info[q]["tri"] for q in rota]
        sobr = np.array([info[q]["sobr"] for q in rota]) if rota else np.array([np.nan])
        print(f"SOC_{s:<2}" + "".join(f"{tri.count(t):>4}" for t in range(4))
              + f"{len(rota):>7}{distancia_rota(df, rota):>12.1f}{sobr.mean():>9.3f}{sobr.std():>9.3f}"
              + f"  {tri[:5]}")
    print(f"\nOK: {len(info)} vítimas, cada uma em uma única rota; crianças só nos SOC "
          f"{SOC_CRIANCAS}. Arquivos em {a.saida}/: cluster_1..{len(rotas)}.txt e planejamento.csv")
