import argparse
import glob
import os

# importa classes
from vs.environment import Env
from exp import Explorer
from soc import Rescuer


def main(vict_folder, env_folder, config_ag_folder):
    # Instantiate the environment
    env = Env(vict_folder, env_folder)

    # número de agentes = número de arquivos de configuração na pasta (5 + 5 no projeto)
    n_exp = len(glob.glob(os.path.join(config_ag_folder, "exp_*.txt")))
    n_soc = len(glob.glob(os.path.join(config_ag_folder, "soc_*.txt")))
    print(f"MAIN: {n_exp} exploradores, {n_soc} socorristas | cfg = {config_ag_folder}")

    exp = []       # agentes exploradores
    soc = []       # agentes socorristas

    # instancia os socorristas primeiro: os exploradores precisam do socorrista mestre (soc[0])
    for i in range(n_soc):
        soc.append(Rescuer(env, os.path.join(config_ag_folder, f"soc_{i+1}.txt")))

    # exploradores enviam o mapa de exploração ao socorrista mestre (SOC_1)
    for i in range(n_exp):
        exp.append(Explorer(env, os.path.join(config_ag_folder, f"exp_{i+1}.txt"), soc[0]))

    # os socorristas precisam se conhecer para executar a estratégia de socorro
    for i in range(n_soc):
        soc[i].set_rescuers(soc)

    env.run()


if __name__ == '__main__':
    print("------------------")
    print("--- INICIO SMA ---")
    print("------------------")
    ap = argparse.ArgumentParser(description="Sistema multiagente de socorro (VictimSim3)")
    ap.add_argument("--env", default="75x75_410v", help="pasta em datasets/env/ (paredes e vítimas)")
    ap.add_argument("--vict", default="410v", help="pasta em datasets/vict/ (sinais vitais)")
    ap.add_argument("--cfg", default=os.path.join("cfg", "relaxada"),
                    help="pasta com exp_*.txt e soc_*.txt (cfg/relaxada ou cfg/restrita)")
    a = ap.parse_args()

    # dataset com sinais vitais das vitimas
    vict_folder = os.path.join(".", "datasets", "vict", a.vict)

    # dataset do ambiente (paredes, posicao das vitimas)
    env_folder = os.path.join(".", "datasets", "env", a.env)

    # folder das configuracoes dos agentes
    config_ag_folder = os.path.abspath(a.cfg)

    main(vict_folder, env_folder, config_ag_folder)
