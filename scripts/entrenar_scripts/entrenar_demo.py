"""
Caso 4 (lava mortal + penalización por paso -0.25). Entrena los agentes del YAML
(por defecto configs/lava_penalizacion.yaml) con todas sus semillas (10-19): ampliación de la demo a 10 semillas.
La semilla 10 sirve también para verla en ventana con buscador_test.py y jugar con buscador_test_human.py.
No pasa por mismos_params de buscador_lava.py: no comprueba los parámetros frente a final.yaml.
"""
from scripts.entrenar_scripts.buscador_train import read_config, train_test
from scripts.entrenar_scripts.buscador_lava import config_lava
import os
import sys

if __name__ == "__main__":
    # uso: python -m scripts.entrenar_scripts.entrenar_demo [configs/lava_penalizacion.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'lava_penalizacion.yaml')
    config = read_config(config_file)
    for agente in config['agentes']:
        for seed in config['semillas']:
            # train_test guarda el modelo y el JSON en la subcarpeta del YAML
            train_test(config_lava(config, agente, seed))
