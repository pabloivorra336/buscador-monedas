"""
Entrenamiento de un agente (como lunar_lander_train.py de clase).
Lee el YAML, fija las semillas, entrena, guarda la tabla Q en models/, hace el test voraz
y los agentes de referencia (aleatorio y heurístico), y guarda todo en un JSON en results/
(como save_results de clase).
uso: python -m scripts.entrenar_scripts.buscador_train [configs/base.yaml]
"""
from agentes.qlearning import QLearning
from agentes.sarsa import SARSA
from agentes.expected_sarsa import ExpectedSARSA
from agentes.aleatorio import Aleatorio
from agentes.heuristico import Heuristico
from entorno.buscador_env import make_env
import matplotlib.pyplot as plt
import numpy as np
import datetime
import random
import time
import json
import yaml
import os
import sys

# valor de «agente» en el YAML → clase del agente
AGENTES = {'qlearning': QLearning,
           'sarsa': SARSA,
           'expected_sarsa': ExpectedSARSA}


def read_config(filename):
    """
    Lee la configuración del experimento (YAML).
    """
    with open(filename, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def model_filename(config):
    """
    Ruta del modelo: models/<subcarpeta>/qtable_<agente>_nivel<nivel>_semilla<s>.pkl
    (subcarpeta opcional; sin ella, '' y la ruta es models/qtable_...).
    """
    return os.path.join('models', config.get('subcarpeta', ''), 'qtable_' + config['agente'] + '_nivel' +
                        str(config['entorno']['nivel']) + '_semilla' + str(config['semilla']) + '.pkl')


def save_results(config, rewards_train, rewards_inline_test, epsilons, victorias_train, puntos_train,
                 pasos_train, lava_train, results_test, results_aleatorio, results_heuristico, tiempo_train):
    """
    Guarda los resultados en results/ como JSON (como save_results de la práctica 7B).
    """
    now = datetime.datetime.now()
    time_string = now.strftime("%Y%m%d_%H%M%S")
    carpeta = os.path.join('results', config.get('subcarpeta', ''))
    experiment_filename = os.path.join(carpeta, 'train_' + config['agente'] + '_nivel' +
                                       str(config['entorno']['nivel']) + '_semilla' +
                                       str(config['semilla']) + '_' + time_string + '.json')
    experiment_data = {
        "time_string": time_string,
        "experiment_filename": experiment_filename,
        "config": config,                     # parámetros, entorno y semilla
        "tiempo_train_s": tiempo_train,
        "rewards_train": [float(r) for r in rewards_train],
        "rewards_inline_test": [float(r) for r in rewards_inline_test],
        "epsilons": [float(e) for e in epsilons],
        # cómo acaba cada episodio de entrenamiento
        "victorias_train": [bool(v) for v in victorias_train],
        "puntos_train": [float(p) for p in puntos_train],
        "pasos_train": [int(n) for n in pasos_train],
        "lava_train": [bool(l) for l in lava_train],
        # test voraz (ε = 0) del agente entrenado
        "rewards_test": [float(r) for r in results_test],
        "mean_reward": float(np.mean(results_test)),
        "std_reward": float(np.std(results_test)),
        # agentes de referencia, mismas condiciones y mismo nº de partidas
        "rewards_aleatorio": [float(r) for r in results_aleatorio],
        "rewards_heuristico": [float(r) for r in results_heuristico]
    }
    os.makedirs(carpeta, exist_ok=True)
    with open(experiment_filename, "w", encoding='utf-8') as f:
        json.dump(experiment_data, f)
    return experiment_filename


def test_referencia(clase, config):
    """
    Test de un agente de referencia (Aleatorio o Heuristico) con el mismo entorno y semilla.
    """
    seed = config['semilla']
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params=config['entorno'])
    environment.action_space.seed(seed)
    environment.reset(seed=seed)
    agente = clase(environment=environment)
    results = agente.test(total_episodes=config['total_episodes_test'])
    environment.close()
    return results


def plot_results(rewards_train, rewards_inline_test, epsilons, filter=False, window1=100, window2=5):
    """
    Como plot_results de clase. Ventanas de suavizado 100 (train) y 5 (tests): las de clase
    (500 y 30) son mayores que el número de tests intermedios si hay pocos episodios.
    """
    if filter:
        rewards_train = np.convolve(np.array(rewards_train), np.ones(window1)/window1, 'valid')
        rewards_inline_test = np.convolve(rewards_inline_test, np.ones(window2) / window2, mode='valid')
    fig, axs = plt.subplots(3)
    fig.suptitle('Episode rewards')
    axs[0].plot(rewards_train)
    axs[0].set_ylabel('Rewards train')
    axs[1].plot(epsilons)
    axs[1].set_ylabel('Epsilon')
    x = np.linspace(0, len(rewards_train), len(rewards_inline_test))
    axs[2].plot(x, rewards_inline_test)
    axs[2].set_ylabel('Rewards inline test')
    axs[2].set_xlabel('Episodes')
    plt.show()


def train_test(config):
    """
    Entrena un agente con la configuración dada, hace el test voraz y los agentes de
    referencia, y guarda el modelo y el JSON. También lo usan buscador_final.py y buscador_penalizacion.py.
    """
    # semillas fijas (la ε-greedy de clase usa random.uniform)
    seed = config['semilla']
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params=config['entorno'])
    # la exploración usa action_space.sample()
    environment.action_space.seed(seed)
    environment.reset(seed=seed)
    total_episodes_train = config['total_episodes_train']
    params = config['params']
    agente = AGENTES[config['agente']](environment=environment, params=params)
    print('LET US LEARN NOW!')
    t0 = time.time()
    # train devuelve 7 listas (en clase, 3): ver el docstring de train en agentes/
    rewards_train, rewards_inline_test, epsilons, victorias_train, puntos_train, pasos_train, lava_train = \
        agente.train(total_episodes=total_episodes_train)
    tiempo_train = time.time() - t0
    os.makedirs(os.path.dirname(model_filename(config)), exist_ok=True)
    agente.save_model(filename=model_filename(config))
    # TEST voraz (ε = 0) y agentes de referencia, y se guarda todo en un JSON
    results_test = agente.test(total_episodes=config['total_episodes_test'])
    environment.close()
    results_aleatorio = test_referencia(Aleatorio, config)
    results_heuristico = test_referencia(Heuristico, config)
    filename = save_results(config, rewards_train, rewards_inline_test, epsilons, victorias_train, puntos_train,
                            pasos_train, lava_train, results_test, results_aleatorio, results_heuristico,
                            tiempo_train)
    print('Test voraz:', np.mean(results_test), '+-', np.std(results_test),
          '| Tiempo de entrenamiento: {0:.1f} s'.format(tiempo_train))
    print('Resultados guardados en', filename)
    return rewards_train, rewards_inline_test, epsilons, results_test, tiempo_train, filename


def train_agente(config_file):
    """
    Lee el YAML, entrena con train_test y dibuja las curvas.
    """
    config = read_config(config_file)
    rewards_train, rewards_inline_test, epsilons, results_test, tiempo_train, filename = train_test(config)
    plot_results(rewards_train, rewards_inline_test, epsilons, filter=True)


if __name__ == "__main__":
    # uso: python -m scripts.entrenar_scripts.buscador_train [configs/base.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'base.yaml')
    train_agente(config_file)
