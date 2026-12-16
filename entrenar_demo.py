"""
DEMO, no es un experimento. Entrena los agentes del YAML (por defecto configs/lava_penalizacion.yaml)
para verlos en ventana con buscador_test.py y jugar con buscador_test_human.py.
No pasa por mismos_params de buscador_lava.py: no se compara con final.yaml ni entra en la memoria.
"""
from buscador_train import read_config, train_test
from buscador_lava import config_lava
import os
import sys

if __name__ == "__main__":
    # uso: python entrenar_demo.py [configs/lava_penalizacion.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'lava_penalizacion.yaml')
    config = read_config(config_file)
    for agente in config['agentes']:
        for seed in config['semillas']:
            # train_test guarda el modelo y el JSON en la subcarpeta del YAML
            train_test(config_lava(config, agente, seed))
