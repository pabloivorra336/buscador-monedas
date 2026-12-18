"""
Experimento con lava mortal (estructura de buscador_penalizacion.py).
Para cada agente y semilla se hace un entrenamiento completo con train_test de
buscador_train.py, con lava_mortal = True. Los modelos y JSON van a la subcarpeta lava/
de models/ y results/, para no pisar los del experimento final ni entrar en sus patrones de glob.
"""
from scripts.entrenar_scripts.buscador_train import read_config, model_filename, train_test
from scripts.entrenar_scripts.buscador_final import config_ejecucion
import numpy as np
import time
import os
import sys

FINAL_FILENAME = os.path.join('configs', 'final.yaml')
CLAVES_LAVA = ['lava_mortal', 'recompensa_lava']


def config_lava(config, agente, seed):
    """
    Configuración de una ejecución: la de buscador_final.py con su subcarpeta.
    """
    config_run = config_ejecucion(config, agente, seed)
    config_run['subcarpeta'] = config['subcarpeta']
    return config_run


def mismos_params(config, config_final):
    """
    True si semillas, entorno (salvo lava_mortal y recompensa_lava), params de cada agente
    y episodios son idénticos a los de final.yaml.
    """
    entorno = {k: v for k, v in config['entorno'].items() if k not in CLAVES_LAVA}
    entorno_final = {k: v for k, v in config_final['entorno'].items() if k not in CLAVES_LAVA}
    return (config['semillas'] == config_final['semillas']
            and entorno == entorno_final
            and config['agentes'] == config_final['agentes']
            and config['total_episodes_train'] == config_final['total_episodes_train']
            and config['total_episodes_test'] == config_final['total_episodes_test'])


def train_lava(config_file):
    config = read_config(config_file)
    # mismas condiciones que el experimento final: si algo cambia, no se empieza
    if not mismos_params(config, read_config(FINAL_FILENAME)):
        print('La configuración no coincide con', FINAL_FILENAME, '; no se empieza.')
        return
    agentes = list(config['agentes'].keys())
    semillas = config['semillas']
    # no sobrescribir resultados anteriores: si algo ya existe, no se empieza
    existentes = [model_filename(config_lava(config, agente, seed))
                  for agente in agentes for seed in semillas]
    existentes = [f for f in existentes if os.path.exists(f)]
    if existentes:
        print('Ya existen estos archivos; no se sobrescriben:', existentes)
        return
    total = len(agentes) * len(semillas)
    n = 0
    t0 = time.time()
    for agente in agentes:
        for seed in semillas:
            n += 1
            # train_test guarda el modelo y el JSON (save_results) de esta ejecución
            result = train_test(config_lava(config, agente, seed))
            results_test, tiempo_train = result[3], result[4]
            print('[{0}/{1}] {2} semilla {3} -> test {4} ({5:.1f} s de entrenamiento, {6:.1f} s en total)'.format(
                n, total, agente, seed, np.mean(results_test), tiempo_train, time.time() - t0))


if __name__ == "__main__":
    # uso: python -m scripts.entrenar_scripts.buscador_lava [configs/lava.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'lava.yaml')
    train_lava(config_file)
