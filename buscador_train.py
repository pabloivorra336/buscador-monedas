from agentes.qlearning import QLearning
from agentes.sarsa import SARSA
from agentes.expected_sarsa import ExpectedSARSA
from entorno.buscador_env import make_env
import matplotlib.pyplot as plt
import numpy as np
import random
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
    Ruta del modelo: models/qtable_<agente>_nivel<nivel>.pkl
    """
    return os.path.join('models', 'qtable_' + config['agente'] + '_nivel' + str(config['entorno']['nivel']) + '.pkl')


def plot_results(rewards_train, rewards_inline_test, epsilons, filter=False, window1=100, window2=5):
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


def train_agente(config_file):
    config = read_config(config_file)
    # semillas fijas (la ε-greedy de clase usa random.uniform)
    seed = config['semilla']
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params=config['entorno'])
    environment.action_space.seed(seed)
    environment.reset(seed=seed)
    total_episodes_train = config['total_episodes_train']
    params = config['params']
    agente = AGENTES[config['agente']](environment=environment, params=params)
    print('LET US LEARN NOW!')
    rewards_train, rewards_inline_test, epsilons = agente.train(total_episodes=total_episodes_train)
    os.makedirs('models', exist_ok=True)
    agente.save_model(filename=model_filename(config))
    plot_results(rewards_train, rewards_inline_test, epsilons, filter=True)


if __name__ == "__main__":
    # uso: python buscador_train.py [configs/base.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'base.yaml')
    train_agente(config_file)
