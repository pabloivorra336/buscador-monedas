from agentes.qlearning import QLearning
from entorno.buscador_env import make_env
from buscador_train import read_config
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


def test_qlearning(config_file):
    render_mode = None
    # render_mode = 'human'
    config = read_config(config_file)
    seed = config['semilla']
    random.seed(seed)
    np.random.seed(seed)
    episodes_test = config['total_episodes_test']
    environment = make_env(params=config['entorno'], render_mode=render_mode)
    environment.reset(seed=seed)
    qlearning = QLearning(environment=environment)
    qlearning.read_model(filename=os.path.join('models', config['modelo']))
    print('Testing mode!')
    results = qlearning.test(total_episodes=episodes_test)
    print('Recompensa media:', np.mean(results), '+-', np.std(results))
    environment.close()
    plot_results(results)


if __name__ == "__main__":
    # uso: python buscador_test.py [configs/base.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'base.yaml')
    test_qlearning(config_file)
