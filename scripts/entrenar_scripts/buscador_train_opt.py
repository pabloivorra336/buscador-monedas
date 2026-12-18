"""
Barrido de alpha y gamma (como taxi_q_learning_train_opt.py de la práctica 6).
Para cada pareja (alpha, gamma) y cada semilla se entrena un agente nuevo y se hace
un test voraz. Se guarda todo en un JSON (como save_results de la práctica 7B) y se
dibuja un mapa de calor con la media del test.
"""
from scripts.entrenar_scripts.buscador_train import AGENTES, read_config
from entorno.buscador_env import make_env
import matplotlib.pyplot as plt
import numpy as np
import datetime
import random
import time
import json
import os
import sys


def save_results(results, config):
    """
    Guarda los resultados del barrido en results/ como JSON (como en la práctica 7B).
    """
    now = datetime.datetime.now()
    time_string = now.strftime("%Y%m%d_%H%M%S")
    # etiqueta opcional del YAML (p. ej. "fino") para no sobrescribir otros barridos
    etiqueta = '_' + config['etiqueta'] if config.get('etiqueta') else ''
    experiment_filename = os.path.join('results', 'barrido_' + config['agente'] + '_nivel' +
                                       str(config['entorno']['nivel']) + etiqueta + '_' + time_string + '.json')
    experiment_data = {
        "time_string": time_string,
        "experiment_filename": experiment_filename,
        "config": config,
        "results": results
    }
    os.makedirs('results', exist_ok=True)
    with open(experiment_filename, "w", encoding='utf-8') as f:
        json.dump(experiment_data, f)
    return experiment_filename


def train_test(config, alpha, gamma, seed):
    """
    Entrena un agente nuevo con (alpha, gamma) y una semilla, y hace el test voraz.
    Mismas semillas que buscador_train.py.
    """
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params=config['entorno'])
    environment.action_space.seed(seed)
    environment.reset(seed=seed)
    # Cuidado: el objeto se crea de nuevo para que la tabla Q empiece de cero
    params = dict(config['params'])
    params['alpha'] = alpha
    params['gamma'] = gamma
    agente = AGENTES[config['agente']](environment=environment, params=params)
    t0 = time.time()
    agente.train(total_episodes=config['total_episodes_train'])
    results_test = agente.test(total_episodes=config['total_episodes_test'])
    tiempo = time.time() - t0
    return {"alpha": alpha,
            "gamma": gamma,
            "semilla": seed,
            "rewards": [float(r) for r in results_test],
            "mean_reward": float(np.mean(results_test)),
            "std_reward": float(np.std(results_test)),
            "tiempo_s": tiempo}


def plot_heatmap(total_results, alphas, gammas, config, n_semillas):
    fig, ax = plt.subplots()
    im = ax.imshow(total_results)
    fig.colorbar(im, ax=ax, label='Recompensa media (test voraz)')
    # Show all ticks and label them with the respective list entries
    # formato :g para que 0.995 y 0.99 salgan distintas
    ax.set_yticks(range(len(alphas)), labels=['{0:g}'.format(alpha) for alpha in alphas])
    ax.set_xticks(range(len(gammas)), labels=['{0:g}'.format(gamma) for gamma in gammas])
    # Loop over data dimensions and create text annotations.
    for i in range(len(alphas)):
        for j in range(len(gammas)):
            ax.text(j, i, '{0:.1f}'.format(total_results[i, j]), ha="center", va="center", color="w")
    ax.set_title('Recompensa media en test voraz (' + config['agente'] + ', nivel ' +
                 str(config['entorno']['nivel']) + ', ' + str(n_semillas) + ' semillas)')
    plt.xlabel("gamma")
    plt.ylabel("alfa")
    fig.tight_layout()
    os.makedirs('figuras', exist_ok=True)
    etiqueta = '_' + config['etiqueta'] if config.get('etiqueta') else ''
    plt.savefig(os.path.join('figuras', 'barrido_' + config['agente'] + '_nivel' +
                             str(config['entorno']['nivel']) + etiqueta + '.png'), dpi=150)
    plt.show()


def train_opt(config_file):
    config = read_config(config_file)
    alphas = config['barrido']['alphas']
    gammas = config['barrido']['gammas']
    semillas = config['barrido']['semillas']
    print('LET US LEARN NOW!')
    results = []
    total_results = np.zeros((len(alphas), len(gammas)))
    for i in range(len(alphas)):
        for j in range(len(gammas)):
            medias = []
            for seed in semillas:
                result = train_test(config, alphas[i], gammas[j], seed)
                results.append(result)
                medias.append(result['mean_reward'])
                print('alpha', alphas[i], 'gamma', gammas[j], 'semilla', seed,
                      '-> test', result['mean_reward'], '({0:.1f} s)'.format(result['tiempo_s']))
            # media de las semillas para el mapa de calor
            total_results[i][j] = np.mean(medias)
    filename = save_results(results, config)
    print('Resultados guardados en', filename)
    plot_heatmap(total_results, alphas, gammas, config, len(semillas))


if __name__ == "__main__":
    # uso: python -m scripts.entrenar_scripts.buscador_train_opt [configs/nivel2.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'nivel2.yaml')
    train_opt(config_file)
