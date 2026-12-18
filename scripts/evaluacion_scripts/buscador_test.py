from entorno.buscador_env import make_env
from scripts.entrenar_scripts.buscador_train import read_config, model_filename, AGENTES
import matplotlib.pyplot as plt
import numpy as np
import random
import os
import sys


def plot_results(rewards_test):
    plt.plot(rewards_test)
    plt.title('Rewards')
    plt.xlabel('Episodes')
    plt.ylabel('Rewards')
    plt.show()


def test_agente(config_file, agente=None, semilla=None, render_mode=None, partidas=None):
    # render_mode: None (sin ventana) o 'human' (ventana para la demo)
    config = read_config(config_file)
    # si se indican agente o semilla, sustituyen a los del YAML (así se carga cualquier modelo)
    if agente is not None:
        config['agente'] = agente
    if semilla is not None:
        config['semilla'] = semilla
    seed = config['semilla']
    random.seed(seed)
    np.random.seed(seed)
    # nº de partidas de test: el del YAML, salvo que se indique otro (demo: 2 o 3)
    episodes_test = config['total_episodes_test'] if partidas is None else partidas
    environment = make_env(params=config['entorno'], render_mode=render_mode)
    environment.reset(seed=seed)
    agente = AGENTES[config['agente']](environment=environment)
    agente.read_model(filename=model_filename(config))
    print('Testing mode!')
    results = agente.test(total_episodes=episodes_test)
    print('Recompensa media:', np.mean(results), '+-', np.std(results))
    environment.close()
    # en la demo (render_mode='human') la partida ya se ve en la ventana: no se abre la gráfica
    if render_mode != 'human':
        plot_results(results)


if __name__ == "__main__":
    # uso: python -m scripts.evaluacion_scripts.buscador_test [config] [agente] [semilla] [human] [partidas]
    # ej. demo: python -m scripts.evaluacion_scripts.buscador_test configs/final.yaml expected_sarsa 10 human 2
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'base.yaml')
    agente = sys.argv[2] if len(sys.argv) > 2 else None
    semilla = int(sys.argv[3]) if len(sys.argv) > 3 else None
    render_mode = 'human' if len(sys.argv) > 4 and sys.argv[4] == 'human' else None
    partidas = int(sys.argv[5]) if len(sys.argv) > 5 else None
    test_agente(config_file, agente, semilla, render_mode, partidas)
