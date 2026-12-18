"""
Estudio de penalización por paso (estructura de buscador_final.py).
Para cada penalización, agente y semilla se hace un entrenamiento completo con train_test de
buscador_train.py. Los modelos y JSON van a la subcarpeta penalizacion/paso_<p>/ de models/ y
results/, para no pisar los del experimento final ni entrar en sus patrones de glob.
"""
from scripts.entrenar_scripts.buscador_train import read_config, model_filename, train_test
from scripts.entrenar_scripts.buscador_final import config_ejecucion
import numpy as np
import time
import os
import sys


def config_penalizacion(config, agente, seed, penalizacion):
    """
    Configuración de una ejecución: la de buscador_final.py con otra penalizacion_paso
    y su subcarpeta.
    """
    config_run = config_ejecucion(config, agente, seed)
    # copia del entorno para no cambiar el diccionario del YAML
    config_run['entorno'] = dict(config['entorno'], penalizacion_paso=penalizacion)
    config_run['subcarpeta'] = os.path.join('penalizacion', 'paso_' + str(penalizacion))
    return config_run


def train_penalizacion(config_file):
    config = read_config(config_file)
    agentes = list(config['agentes'].keys())
    semillas = config['semillas']
    penalizaciones = config['penalizaciones']
    # no sobrescribir resultados anteriores: si algo ya existe, no se empieza
    existentes = [model_filename(config_penalizacion(config, agente, seed, p))
                  for p in penalizaciones for agente in agentes for seed in semillas]
    existentes = [f for f in existentes if os.path.exists(f)]
    if existentes:
        print('Ya existen estos archivos; no se sobrescriben:', existentes)
        return
    total = len(penalizaciones) * len(agentes) * len(semillas)
    n = 0
    t0 = time.time()
    for p in penalizaciones:
        for agente in agentes:
            for seed in semillas:
                n += 1
                # train_test guarda el modelo y el JSON (save_results) de esta ejecución
                result = train_test(config_penalizacion(config, agente, seed, p))
                results_test, tiempo_train = result[3], result[4]
                print('[{0}/{1}] penalización {2}, {3} semilla {4} -> test {5} ({6:.1f} s de entrenamiento, '
                      '{7:.1f} s en total)'.format(n, total, p, agente, seed, np.mean(results_test),
                                                  tiempo_train, time.time() - t0))


if __name__ == "__main__":
    # uso: python -m scripts.entrenar_scripts.buscador_penalizacion [configs/penalizacion.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'penalizacion.yaml')
    train_penalizacion(config_file)
