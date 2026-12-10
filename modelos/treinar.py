"""
B1 — Retreino dos modelos da T1 (classificador de tri) e da T2 (regressor de sobr)
dentro do ambiente si-final (scikit-learn 1.7.2).

Uso (na raiz do repositório):
    python modelos/treinar.py

Lê:   datasets/treino/10000v/data.csv   (treino, versão oficial atual do professor)
      datasets/treino/1300v/data.csv    (só para conferir que o retreino deu certo)
Grava: modelos/classificador.joblib, modelos/regressor.joblib, modelos/info.json

Cada .joblib é um Pipeline completo (normalizador + rede). Quem usa o modelo só chama
modelo.predict(X) com as 10 features cruas; não existe mais scaler.joblib separado.
"""
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---------------------------------------------------------------- escolha do trio
# Trocar aqui (e só aqui) se a decisão mudar: "murilo", "nemetz" ou "felipe".
ESCOLHA = {"t1": "nemetz", "t2": "felipe"}

SEED = 42
FEATURES = ["idade", "fc", "fr", "pas", "spo2", "temp", "pr", "sg", "fx", "queim"]  # vs[1:11]

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
TREINO = os.path.join(RAIZ, "datasets", "treino", "10000v", "data.csv")
CEGO = os.path.join(RAIZ, "datasets", "treino", "1300v", "data.csv")


# ---------------------------------------------------------------- melhores RNs de cada um
# Hiperparâmetros copiados das tarefas 1 e 2 (a configuração "E" de cada um).
# Quem salvava o scaler separado (T2 do Felipe e do Nemetz) agora tem o scaler dentro do
# Pipeline: o resultado é idêntico (o scaler é ajustado em todo X e a rede no X transformado).

def t1_murilo():
    return Pipeline([("scaler", StandardScaler()),
                     ("mlp", MLPClassifier(hidden_layer_sizes=(32, 16), activation="tanh",
                                           solver="sgd", learning_rate_init=0.03,
                                           max_iter=300, random_state=SEED))])


def t1_nemetz():
    return Pipeline([("scaler", StandardScaler()),
                     ("mlp", MLPClassifier(hidden_layer_sizes=(16, 16), activation="relu",
                                           solver="adam", learning_rate_init=0.001, alpha=1e-4,
                                           max_iter=500, random_state=SEED))])


def t1_felipe():
    return Pipeline([("scaler", MinMaxScaler()),
                     ("mlp", MLPClassifier(hidden_layer_sizes=(16, 16), activation="tanh",
                                           solver="sgd", learning_rate_init=0.03,
                                           max_iter=200, random_state=SEED))])


def t2_murilo():
    return Pipeline([("scaler", StandardScaler()),
                     ("mlp", MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh",
                                          solver="adam", learning_rate_init=0.001,
                                          early_stopping=True, n_iter_no_change=20,
                                          max_iter=500, random_state=SEED))])


def t2_nemetz():
    return Pipeline([("scaler", StandardScaler()),
                     ("mlp", MLPRegressor(hidden_layer_sizes=(256, 256, 256), activation="relu",
                                          solver="adam", learning_rate_init=0.001, alpha=0.0,
                                          max_iter=1000, random_state=SEED))])


def t2_felipe():
    return Pipeline([("scaler", MinMaxScaler(feature_range=(-1, 1))),
                     ("mlp", MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh",
                                          solver="sgd", learning_rate_init=0.03,
                                          max_iter=500, tol=1e-7, n_iter_no_change=50,
                                          random_state=SEED))])


MODELOS = {
    "t1": {"murilo": t1_murilo, "nemetz": t1_nemetz, "felipe": t1_felipe},
    "t2": {"murilo": t2_murilo, "nemetz": t2_nemetz, "felipe": t2_felipe},
}


def main():
    df = pd.read_csv(TREINO)
    cego = pd.read_csv(CEGO)
    X, Xc = df[FEATURES], cego[FEATURES]
    info = {"sklearn": sklearn.__version__, "seed": SEED, "features": FEATURES,
            "treino": os.path.relpath(TREINO, RAIZ), "n_treino": int(len(df))}

    # T1: classificador de tri (0 verde, 1 amarelo, 2 vermelho, 3 preto)
    t0 = time.time()
    clf = MODELOS["t1"][ESCOLHA["t1"]]().fit(X, df["tri"].astype(int))
    p = clf.predict(Xc)
    info["t1"] = {"autor": ESCOLHA["t1"], "modelo": repr(clf.named_steps["mlp"]),
                  "scaler": type(clf.named_steps["scaler"]).__name__,
                  "f1_macro_1300v": float(f1_score(cego["tri"], p, average="macro")),
                  "acuracia_1300v": float(accuracy_score(cego["tri"], p)),
                  "segundos": round(time.time() - t0, 1)}
    joblib.dump(clf, os.path.join(AQUI, "classificador.joblib"))
    print(f"T1 ({ESCOLHA['t1']}): F1 macro 1300v = {info['t1']['f1_macro_1300v']:.4f} "
          f"| acurácia = {info['t1']['acuracia_1300v']:.4f} | {info['t1']['segundos']} s")

    # T2: regressor de sobr (probabilidade de sobrevivência)
    t0 = time.time()
    reg = MODELOS["t2"][ESCOLHA["t2"]]().fit(X, df["sobr"].astype(float))
    p = np.clip(reg.predict(Xc), 0.0, 1.0)  # sobr é probabilidade: corta extrapolações
    mse = float(mean_squared_error(cego["sobr"], p))
    info["t2"] = {"autor": ESCOLHA["t2"], "modelo": repr(reg.named_steps["mlp"]),
                  "scaler": type(reg.named_steps["scaler"]).__name__,
                  "mse_1300v": mse, "rmse_1300v": float(np.sqrt(mse)),
                  "segundos": round(time.time() - t0, 1)}
    joblib.dump(reg, os.path.join(AQUI, "regressor.joblib"))
    print(f"T2 ({ESCOLHA['t2']}): MSE 1300v = {mse:.5f} | RMSE = {np.sqrt(mse):.5f} "
          f"| {info['t2']['segundos']} s")

    with open(os.path.join(AQUI, "info.json"), "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"Salvos em modelos/: classificador.joblib, regressor.joblib, info.json "
          f"(scikit-learn {sklearn.__version__})")


if __name__ == "__main__":
    main()
