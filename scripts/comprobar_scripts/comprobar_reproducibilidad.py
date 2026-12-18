"""
Comprueba que los resultados guardados se pueden reproducir. No escribe nada en results/ ni en models/.
1) Los 30 modelos del experimento final: test voraz y comparación con mean_reward del JSON.
2) Máximo exacto (BFS de optimo_exacto.py) = 19.
3) Validación cruzada de la BFS con el entorno real (26 096 transiciones).
"""
from scripts.entrenar_scripts.buscador_train import read_config, model_filename, AGENTES
from scripts.entrenar_scripts.buscador_final import config_ejecucion
from entorno.buscador_env import make_env
import numpy as np
import random
import glob
import json
import os
import sys


def comprobar_modelos(config_file=os.path.join('configs', 'final.yaml')):
    config = read_config(config_file)
    coinciden = 0
    total = 0
    for agente in config['agentes']:
        for seed in config['semillas']:
            config_run = config_ejecucion(config, agente, seed)
            # JSON de esta ejecución: results/train_<agente>_nivel2_semilla<s>_<fecha>.json
            patron = os.path.join('results', 'train_' + agente + '_nivel' + str(config['entorno']['nivel']) +
                                  '_semilla' + str(seed) + '_*.json')
            ficheros = glob.glob(patron)
            assert len(ficheros) == 1, f'Se esperaba un JSON para {patron}: {ficheros}'
            with open(ficheros[0], 'r', encoding='utf-8') as f:
                mean_json = json.load(f)['mean_reward']
            # test voraz como en buscador_test.py (semillas fijas, ε = 0)
            random.seed(seed)
            np.random.seed(seed)
            environment = make_env(params=config['entorno'])
            environment.reset(seed=seed)
            agente_obj = AGENTES[agente](environment=environment)
            agente_obj.read_model(filename=model_filename(config_run))
            results = agente_obj.test(total_episodes=config['total_episodes_test'])
            environment.close()
            mean_test = float(np.mean(results))
            total += 1
            if mean_test == mean_json:
                coinciden += 1
            else:
                print('NO coincide:', agente, 'semilla', seed, '| test', mean_test, '| JSON', mean_json)
    print('1) Modelos que coinciden con su JSON:', coinciden, 'de', total)
    assert total == 30 and coinciden == 30


def tiene_main(filename=os.path.join('scripts', 'evaluacion_scripts', 'optimo_exacto.py')):
    # se mira el texto del archivo SIN importarlo
    with open(filename, 'r', encoding='utf-8') as f:
        return 'if __name__ == "__main__":' in f.read()


if __name__ == "__main__":
    comprobar_modelos()

    # Antes de importar optimo_exacto.py: debe tener el bloque __main__,
    # si no, al importarlo se ejecutaría y sobrescribiría results/optimo_exacto.json
    if not tiene_main():
        print('PARADA: optimo_exacto.py no tiene if __name__ == "__main__": (no se importa)')
        sys.exit(1)
    from scripts.evaluacion_scripts.optimo_exacto import bfs, validar_con_entorno, puntos, META, LIMITE_PASOS, \
        UMBRAL_PUNTOS, RECOMPENSA_META, RECOMPENSA_META_SIN_UMBRAL

    # 2) Máximo: el mismo cálculo que el bloque __main__ de optimo_exacto.py
    pasos, anterior = bfs()
    recompensas = []
    for e in pasos:
        if e[0] == META and pasos[e] <= LIMITE_PASOS:
            p = puntos(e[1])
            recompensas.append(p + (RECOMPENSA_META if p >= UMBRAL_PUNTOS else RECOMPENSA_META_SIN_UMBRAL))
    maximo = max(recompensas)
    print('2) Máximo exacto (BFS):', maximo)
    assert maximo == 19

    # 3) Validación cruzada con el entorno real (tiene sus propios asserts)
    n_estados, transiciones, contadores = validar_con_entorno(pasos, anterior)
    print('3) Validación cruzada:', n_estados, 'estados,', transiciones, 'transiciones, todas OK')
    assert transiciones == 26096
    print('REPRODUCIBILIDAD OK')
