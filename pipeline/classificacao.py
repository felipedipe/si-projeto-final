"""
B2 — Classificação (T1) e regressão (T2) das vítimas encontradas pelos exploradores.

    prever(vitimas) -> DataFrame com colunas seq, vid, x, y, idade, tri, sobr (uma linha por vítima)

`vitimas` é o dict do Contrato 1:
    {seq: ((x, y), [vid, idade, fc, fr, pas, spo2, temp, pr, sg, fx, queim, gcs, avpu])}
As entradas dos modelos são vs[1:11] = idade ... queim. gcs e avpu NÃO entram (proibidas na T1/T2).

Teste sozinho (na raiz do repositório):
    python -m pipeline.classificacao                       # 75x75_410v
    python -m pipeline.classificacao --env 94x94_408v --vict 408v
Monta o dict direto dos arquivos do ambiente (sem depender do mapa-oráculo) e compara com o
tri/sobr verdadeiros do data.csv.
"""
import os
import runpy

import joblib
import numpy as np
import pandas as pd

FEATURES = ["idade", "fc", "fr", "pas", "spo2", "temp", "pr", "sg", "fx", "queim"]

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASTA_MODELOS = os.path.join(RAIZ, "modelos")

_modelos = None  # cache: os .joblib são lidos uma vez só


def carregar_modelos():
    """Abre classificador e regressor. Se os .joblib não abrirem (ex.: outra versão do
    scikit-learn na máquina do teste cego), retreina na hora com modelos/treinar.py (~10 s)."""
    global _modelos
    if _modelos is None:
        arq_clf = os.path.join(PASTA_MODELOS, "classificador.joblib")
        arq_reg = os.path.join(PASTA_MODELOS, "regressor.joblib")
        try:
            _modelos = (joblib.load(arq_clf), joblib.load(arq_reg))
        except Exception as e:
            print(f"PIPELINE: não consegui abrir os modelos ({type(e).__name__}: {e}); retreinando...")
            runpy.run_path(os.path.join(PASTA_MODELOS, "treinar.py"), run_name="__main__")
            _modelos = (joblib.load(arq_clf), joblib.load(arq_reg))
    return _modelos


def prever(vitimas):
    """Devolve um DataFrame (ordenado por seq) com a posição, a idade e o tri/sobr previstos."""
    colunas = ["seq", "vid", "x", "y", "idade", "tri", "sobr"]
    if not vitimas:
        return pd.DataFrame(columns=colunas)

    linhas = []
    for seq, ((x, y), vs) in sorted(vitimas.items()):
        linhas.append([seq, vs[0], x, y, *vs[1:11]])
    df = pd.DataFrame(linhas, columns=["seq", "vid", "x", "y"] + FEATURES)
    df[["seq", "vid", "x", "y", "idade"]] = df[["seq", "vid", "x", "y", "idade"]].astype(int)

    clf, reg = carregar_modelos()
    X = df[FEATURES]
    df["tri"] = clf.predict(X).astype(int)                       # 0 verde, 1 amarelo, 2 vermelho, 3 preto
    df["sobr"] = np.clip(reg.predict(X), 0.0, 1.0)               # probabilidade: corta extrapolações
    return df[colunas].reset_index(drop=True)


# ------------------------------------------------------------------ teste sozinho

def vitimas_do_ambiente(env, vict):
    """Monta o dict do Contrato 1 a partir dos arquivos do simulador.
    seq = linha de env_victims.txt (começa em 0); vid = linha do data.csv (começa em 1);
    (x, y) relativos à base. Devolve também o data.csv com o tri/sobr verdadeiros."""
    pasta_env = os.path.join(RAIZ, "datasets", "env", env)
    with open(os.path.join(pasta_env, "env_config.txt")) as f:
        for linha in f:
            if linha.startswith("BASE"):
                bx, by = (int(v) for v in linha.split(None, 1)[1].split(","))
    with open(os.path.join(pasta_env, "env_victims.txt")) as f:
        posicoes = [tuple(int(v) for v in l.split(",")[:2]) for l in f if l.strip()]
    dados = pd.read_csv(os.path.join(RAIZ, "datasets", "vict", vict, "data.csv"))
    vitimas = {}
    for seq, (x, y) in enumerate(posicoes):
        r = dados.iloc[seq]
        sinais = [seq + 1] + [r[c] for c in FEATURES] + [r["gcs"], r["avpu"]]
        vitimas[seq] = ((x - bx, y - by), sinais)
    return vitimas, dados.iloc[:len(posicoes)].reset_index(drop=True)


if __name__ == "__main__":
    import argparse
    import time

    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_squared_error

    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="75x75_410v")
    ap.add_argument("--vict", default="410v")
    a = ap.parse_args()

    vitimas, verdade = vitimas_do_ambiente(a.env, a.vict)
    t0 = time.time()
    df = prever(vitimas)
    print(f"{len(df)} vítimas previstas em {time.time() - t0:.2f} s")
    print(df.head().to_string(index=False))

    real_tri = verdade["tri"].to_numpy()
    real_sobr = verdade["sobr"].to_numpy()
    print(f"\nT1 tri  -> F1 macro {f1_score(real_tri, df['tri'], average='macro'):.4f} | "
          f"acurácia {accuracy_score(real_tri, df['tri']):.4f}")
    print("Matriz de confusão (linha = real, coluna = previsto; 0 VD, 1 AM, 2 VM, 3 PR):")
    print(confusion_matrix(real_tri, df["tri"], labels=[0, 1, 2, 3]))
    mse = mean_squared_error(real_sobr, df["sobr"])
    print(f"T2 sobr -> MSE {mse:.5f} | RMSE {np.sqrt(mse):.5f}")
    print(f"Crianças (idade <= 12): {int((df['idade'] <= 12).sum())}")
