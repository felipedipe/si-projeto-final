"""
B3 — Clustering das vítimas (T3 do Murilo), em forma de função.

Estratégia (a mesma da T3):
  * Vítimas com idade <= 12 só podem ser socorridas pelos SOC 1 e 2. Por isso crianças e adultos
    são agrupados SEPARADAMENTE: nenhum cluster mistura os dois, e a regra fica garantida já aqui.
  * Em cada grupo, K-Means sobre (x, y, sobr) padronizados: junta vítimas próximas no mapa e com
    gravidade parecida.
  * Nada fixo do 75x75: o número de clusters sai do número de socorristas. Testamos m = 1, 2 e 3
    clusters por socorrista (K = m * n_soc) e ficamos com o m de maior silhueta global.
    No 75x75 isso dá as mesmas parametrizações da T3: (2,3), (4,6), (6,9).

    agrupar(df, n_soc=5, soc_criancas=(1, 2)) -> (df com colunas "cluster" e "crianca", tabela)

Teste sozinho (na raiz do repositório):
    python -m pipeline.clustering
    python -m pipeline.clustering --env 94x94_408v --vict 408v
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

IDADE_CRIANCA = 12
CRITERIO = ["x", "y", "sobr"]
CLUSTERS_POR_SOCORRISTA = (1, 2, 3)   # parametrizações comparadas (como na T3)
SEED = 42


def _kmeans(X, k):
    """K-Means com k limitado ao número de pontos. Devolve rótulos 0..k-1."""
    k = min(k, len(X))
    if k <= 1:
        return np.zeros(len(X), dtype=int)
    return KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(X)


def _particao(X, crianca, kc, ka):
    """K-Means separado para crianças (kc clusters) e adultos (ka clusters).
    Rótulos globais: crianças primeiro (0..kc-1), depois adultos."""
    rot = np.empty(len(X), dtype=int)
    desloc = 0
    for mascara, k in ((crianca, kc), (~crianca, ka)):
        if mascara.any():
            r = _kmeans(X[mascara], k)
            rot[mascara] = r + desloc
            desloc += r.max() + 1
    return rot


def agrupar(df, n_soc=5, soc_criancas=(1, 2)):
    """df: saída de classificacao.prever (precisa de x, y, sobr, idade).
    Devolve (df com "cluster" = 1..K e "crianca", tabela das parametrizações testadas)."""
    df = df.copy()
    df["crianca"] = df["idade"] <= IDADE_CRIANCA
    n = len(df)
    if n == 0:
        df["cluster"] = pd.Series(dtype=int)
        return df, pd.DataFrame()

    X = StandardScaler().fit_transform(df[CRITERIO])
    crianca = df["crianca"].to_numpy()
    tem_criancas, tem_adultos = crianca.any(), (~crianca).any()

    linhas, particoes = [], {}
    for m in CLUSTERS_POR_SOCORRISTA:
        # crianças: m clusters para cada socorrista que pode atendê-las; adultos: o resto
        kc = m * len(soc_criancas) if tem_criancas else 0
        ka = (m * n_soc - kc) if tem_adultos else 0
        if not tem_criancas:
            ka = m * n_soc
        rot = _particao(X, crianca, kc, ka)
        k_real = len(np.unique(rot))
        sil = silhouette_score(X, rot) if 2 <= k_real <= n - 1 else float("nan")
        linhas.append({"m": m, "K_criancas": kc, "K_adultos": ka, "K": k_real, "silhueta": sil})
        particoes[m] = rot

    tabela = pd.DataFrame(linhas)
    validas = tabela.dropna(subset=["silhueta"])
    m_escolhido = int(validas.loc[validas["silhueta"].idxmax(), "m"]) if len(validas) else 1
    tabela["escolhido"] = tabela["m"] == m_escolhido

    df["cluster"] = particoes[m_escolhido] + 1   # clusters numerados a partir de 1
    return df, tabela


if __name__ == "__main__":
    import argparse
    import time

    from pipeline.classificacao import prever, vitimas_do_ambiente

    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="75x75_410v")
    ap.add_argument("--vict", default="410v")
    a = ap.parse_args()

    vitimas, _ = vitimas_do_ambiente(a.env, a.vict)
    t0 = time.time()
    df, tabela = agrupar(prever(vitimas))
    print(f"Clustering em {time.time() - t0:.2f} s\n")
    print(tabela.round(4).to_string(index=False))

    resumo = df.groupby("cluster").agg(
        vitimas=("seq", "size"), criancas=("crianca", "sum"),
        cx=("x", "mean"), cy=("y", "mean"), sobr_media=("sobr", "mean"),
        VD=("tri", lambda s: int((s == 0).sum())), AM=("tri", lambda s: int((s == 1).sum())),
        VM=("tri", lambda s: int((s == 2).sum())), PR=("tri", lambda s: int((s == 3).sum())))
    print("\n" + resumo.round(2).to_string())

    misturados = resumo[(resumo["criancas"] > 0) & (resumo["criancas"] < resumo["vitimas"])]
    assert misturados.empty, f"cluster misturando crianças e adultos: {list(misturados.index)}"
    assert len(df) == len(vitimas), "alguma vítima ficou sem cluster"
    print("\nOK: todas as vítimas têm cluster e nenhum cluster mistura crianças e adultos.")
