import os
import sys
import json
import pickle
import numpy as np
from scripts.evaluacion_scripts.optimo_exacto import bfs, META, LIMITE_PASOS

# Estados visitados por los agentes del experimento final (nivel 2, 10 semillas por método).
# Definición (fijada antes de ver resultados): estado visitado = estado (fila, columna, monedas)
# con algún valor de acción distinto de cero en la Q-table final, excluyendo los estados de la meta.
# Es una cota inferior: un estado visitado con todos sus valores exactamente a cero no se cuenta.
DEFINICION = ("Estado visitado = estado (fila, columna, monedas) con algún valor de acción "
              "distinto de cero en la Q-table final, excluyendo los estados de la meta.")
METODOS = ['qlearning', 'sarsa', 'expected_sarsa']
SEMILLAS = list(range(10, 20))
TAMANO_REFERENCIA = 6893


def convertir_clave(k):
    """
    (fila, columna, f1..f8) -> ((fila, columna), (f1..f8)), el formato de bfs().
    """
    if len(k) != 10:
        raise ValueError('Clave con %d elementos (se esperaban 10): %s' % (len(k), k))
    return ((int(k[0]), int(k[1])), tuple(int(x) for x in k[2:]))


if __name__ == "__main__":
    # Conjunto de referencia: alcanzables en <= 50 pasos, sin la meta
    pasos, _ = bfs()
    referencia = {e for e in pasos if e[0] != META and pasos[e] <= LIMITE_PASOS}
    if len(referencia) != TAMANO_REFERENCIA:
        print('ERROR: el conjunto de referencia tiene %d estados (se esperaban %d)'
              % (len(referencia), TAMANO_REFERENCIA))
        sys.exit(1)
    print('Conjunto de referencia: %d estados (alcanzables en <= %d pasos, sin la meta)'
          % (len(referencia), LIMITE_PASOS))

    por_semilla = []
    archivos = []
    for metodo in METODOS:
        for semilla in SEMILLAS:
            archivo = os.path.join('models', 'qtable_%s_nivel2_semilla%d.pkl' % (metodo, semilla))
            if not os.path.exists(archivo):
                raise FileNotFoundError(archivo)
            with open(archivo, 'rb') as f:
                q_table = pickle.load(f)
            archivos.append(archivo)

            n_ceros = 0
            n_meta = 0
            visitados = set()
            for k, valores in q_table.items():
                estado = convertir_clave(k)
                todo_ceros = not np.any(np.asarray(valores) != 0)
                if todo_ceros:
                    n_ceros += 1
                if estado[0] == META:
                    n_meta += 1
                elif not todo_ceros:
                    visitados.add(estado)

            # Coherencia: todo estado visitado debe estar en el conjunto de referencia
            fuera = sorted(visitados - referencia)
            if fuera:
                print('ERROR de coherencia: %s semilla %d: %d estados visitados fuera de la referencia'
                      % (metodo, semilla, len(fuera)))
                for e in fuera[:5]:
                    print('  ', e, 'pasos BFS =', pasos.get(e))
                sys.exit(1)

            dato = {'metodo': metodo, 'semilla': semilla, 'archivo': archivo,
                    'visitados': len(visitados),
                    'proporcion': len(visitados) / len(referencia),
                    'len_q_table': len(q_table),
                    'entradas_todo_ceros': n_ceros,
                    'entradas_meta': n_meta}
            por_semilla.append(dato)
            print('%-15s semilla %d: visitados %5d (%.1f %%) | len %5d | todo ceros %5d | meta %3d'
                  % (metodo, semilla, dato['visitados'], 100 * dato['proporcion'],
                     dato['len_q_table'], n_ceros, n_meta))

    print('Coherencia: todos los estados visitados están en el conjunto de referencia.')

    # Resumen por método
    resumen = {}
    print()
    for metodo in METODOS:
        datos = [d for d in por_semilla if d['metodo'] == metodo]
        v = np.array([d['visitados'] for d in datos])
        resumen[metodo] = {
            'semillas': len(datos),
            'visitados_media': float(np.mean(v)),
            'visitados_mediana': float(np.median(v)),
            'visitados_min': int(np.min(v)),
            'visitados_max': int(np.max(v)),
            'proporcion_media': float(np.mean(v) / len(referencia)),
            'proporcion_min': float(np.min(v) / len(referencia)),
            'proporcion_max': float(np.max(v) / len(referencia)),
            'len_q_table_media': float(np.mean([d['len_q_table'] for d in datos])),
            'entradas_todo_ceros_media': float(np.mean([d['entradas_todo_ceros'] for d in datos])),
            'entradas_meta_media': float(np.mean([d['entradas_meta'] for d in datos])),
        }
        r = resumen[metodo]
        print('%-15s visitados: media %.1f (%.1f %%), mediana %.1f, min-max %d-%d (%.1f-%.1f %%)'
              % (metodo, r['visitados_media'], 100 * r['proporcion_media'], r['visitados_mediana'],
                 r['visitados_min'], r['visitados_max'],
                 100 * r['proporcion_min'], 100 * r['proporcion_max']))
        print('%-15s len medio %.1f | todo ceros medio %.1f | meta medio %.1f'
              % ('', r['len_q_table_media'], r['entradas_todo_ceros_media'], r['entradas_meta_media']))

    salida = {
        'definicion': DEFINICION,
        'cota_inferior': ('Es una cota inferior: un estado visitado con todos sus valores '
                          'exactamente a cero no se cuenta.'),
        'nota_len_q_table': ('len(q_table) sobrecuenta: el defaultdict crea entradas (todo ceros) '
                             'al consultar estados, e incluye estados de la meta.'),
        'conjunto_referencia': {
            'definicion': 'estados (casilla, monedas) alcanzables en <= %d pasos, sin la meta (bfs de optimo_exacto.py)' % LIMITE_PASOS,
            'tamano': len(referencia)},
        'archivos': archivos,
        'por_semilla': por_semilla,
        'resumen_por_metodo': resumen,
    }
    with open(os.path.join('results', 'estados_visitados.json'), 'w', encoding='utf-8') as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    print('\nGuardado en results/estados_visitados.json')
