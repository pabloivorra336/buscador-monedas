from agentes.qlearning import QLearning
from entorno.buscador_env import make_env
import matplotlib.pyplot as plt
import numpy as np
import random
import yaml
import os
import sys


def read_config(filename):
    """
    Lee la configuración del experimento (YAML).
    """
    with open(filename, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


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


def train_qlearning(config_file):
    config = read_config(config_file)
    # semillas fijas (la ε-greedy de clase usa random.uniform)
    seed = config['semilla']
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params=config['entorno'])
    environment.action_space.seed(seed)
    environment.reset(seed=seed)
    total_episodes_train = config['total_episodes_train']
    params = config['agente']
    qlearning = QLearning(environment=environment, params=params)
    print('LET US LEARN NOW!')
    rewards_train, rewards_inline_test, epsilons = qlearning.train(total_episodes=total_episodes_train)
    os.makedirs('models', exist_ok=True)
    qlearning.save_model(filename=os.path.join('models', config['modelo']))
    plot_results(rewards_train, rewards_inline_test, epsilons, filter=True)


if __name__ == "__main__":
    # uso: python buscador_train.py [configs/base.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'base.yaml')
    train_qlearning(config_file)
