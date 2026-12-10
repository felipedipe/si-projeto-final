"""
B4 — Atribuição dos clusters aos socorristas (estratégia da T3 do Murilo), em forma de função.

    atribuir(df, n_soc=5, soc_criancas=(1, 2)) -> ({soc: [clusters na ordem de atendimento]}, info)

Regras:
  * Prioridade de um cluster = média do peso de triagem das suas vítimas
    (vermelho 3, amarelo 2, verde 1, preto 0). Empate: centróide mais perto da base.
  * Distribuição gulosa equilibrando a carga (nº de vítimas): cada cluster vai para o socorrista
    elegível que tem menos vítimas até o momento.
      1º) clusters de crianças -> só SOC 1 e 2 (regra do enunciado);
      2º) clusters de adultos  -> qualquer socorrista (o enunciado permite que SOC 1 e 2 salvem
          adultos). Adaptação em relação à T3, onde adultos iam só para 3, 4 e 5: num mapa com
          poucas ou nenhuma criança (ex.: 94x94_408v tem zero), SOC 1 e 2 ficariam parados.
  * Cada socorrista atende os seus clusters do mais prioritário para o menos prioritário.
  * assert final: nenhuma vítima com idade <= 12 nos socorristas fora de soc_criancas.
"""
import numpy as np
import pandas as pd

PESO_PRIORIDADE = {2: 3, 1: 2, 0: 1, 3: 0}   # vermelho > amarelo > verde > preto
IDADE_CRIANCA = 12


def info_clusters(df):
    """Uma linha por cluster: tamanho, se é de crianças, prioridade e distância do centróide à base."""
    d = df.assign(peso=df["tri"].map(PESO_PRIORIDADE))
    info = d.groupby("cluster").agg(vitimas=("seq", "size"), crianca=("crianca", "any"),
                                    prioridade=("peso", "mean"), cx=("x", "mean"), cy=("y", "mean"))
    info["dist_base"] = np.hypot(info["cx"], info["cy"])
    return info.sort_values(["prioridade", "dist_base"], ascending=[False, True])


def atribuir(df, n_soc=5, soc_criancas=(1, 2)):
    """df: saída de clustering.agrupar. Devolve ({soc: [clusters]}, info dos clusters com o dono)."""
    socorristas = list(range(1, n_soc + 1))
    soc_criancas = tuple(s for s in soc_criancas if s in socorristas)
    ordem = {s: [] for s in socorristas}
    carga = {s: 0 for s in socorristas}
    if df.empty:
        return ordem, pd.DataFrame()

    info = info_clusters(df)
    dono = {}
    for eh_crianca, elegiveis in ((True, soc_criancas), (False, socorristas)):
        for c, r in info[info["crianca"] == eh_crianca].iterrows():   # já em ordem de prioridade
            s = min(elegiveis, key=lambda s: (carga[s], s))            # menos carregado; empate: menor nº
            carga[s] += int(r["vitimas"])
            dono[c] = s
    info["socorrista"] = pd.Series(dono)

    # cada socorrista atende do cluster mais prioritário para o menos (a ordem de info)
    for c in info.index:
        ordem[int(info.at[c, "socorrista"])].append(int(c))

    # verificações
    todos = sorted(c for cs in ordem.values() for c in cs)
    assert todos == sorted(df["cluster"].unique()), "cluster sem dono ou com dois donos"
    for s in socorristas:
        if s not in soc_criancas:
            idades = df.loc[df["cluster"].isin(ordem[s]), "idade"]
            assert (idades > IDADE_CRIANCA).all(), f"SOC_{s} recebeu vítima com idade <= {IDADE_CRIANCA}"
    return ordem, info.reset_index()


if __name__ == "__main__":
    import argparse

    from pipeline.classificacao import prever, vitimas_do_ambiente
    from pipeline.clustering import agrupar

    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="75x75_410v")
    ap.add_argument("--vict", default="410v")
    a = ap.parse_args()

    vitimas, _ = vitimas_do_ambiente(a.env, a.vict)
    df, _ = agrupar(prever(vitimas))
    ordem, info = atribuir(df)
    print(info.round(2).to_string(index=False))
    print()
    for s, cs in ordem.items():
        sub = df[df["cluster"].isin(cs)]
        print(f"SOC_{s}: clusters {cs} | {len(sub)} vítimas | crianças {int(sub['crianca'].sum())} "
              f"| VD {int((sub['tri'] == 0).sum())} AM {int((sub['tri'] == 1).sum())} "
              f"VM {int((sub['tri'] == 2).sum())} PR {int((sub['tri'] == 3).sum())}")
    print("\nOK: assert das crianças passou.")
