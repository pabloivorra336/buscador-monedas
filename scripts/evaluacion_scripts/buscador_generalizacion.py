"""
Prueba de generalización (diseño fijado antes de ver resultados).
Los 30 modelos del experimento final (configs/final.yaml: 3 métodos x semillas 10-19) se prueban,
SIN reentrenar, en los 11 mapas de results/mapas_variantes.json (misma lava, inicio y meta;
solo cambian las monedas). Referencias: aleatorio y heurístico en cada mapa.
Medidas: victoria, puntos, pasos, recompensa, máximo exacto - recompensa, cómo acaba la partida
y % de pasos en estados que no están en la tabla Q.
Comprobación: en el mapa control, la recompensa de cada modelo es la media de rewards_test de su JSON.
Solo describe: no hay comparaciones estadísticas ni figuras.
"""
import glob
import json
import os
import random
import sys
import time

import numpy as np

from scripts.entrenar_scripts.buscador_train import read_config, model_filename, AGENTES
from scripts.figuras_scripts.analisis_final import METODOS, NOMBRES, DDOF
from scripts.figuras_scripts.analisis_lava import estadisticas, lineas_tabla_md
from agentes.aleatorio import Aleatorio
from agentes.heuristico import Heuristico
from scripts.evaluacion_scripts.mapas_variantes import MAPAS_FILENAME, make_env_mapa

SALIDA_JSON = os.path.join('results', 'generalizacion.json')
SALIDA_MD = os.path.join('results', 'tabla_generalizacion.md')
TOLERANCIA = 1e-9
REFERENCIAS = ['aleatorio', 'heuristico']
FINALES = ['victoria', 'meta_sin_umbral', 'tiempo_agotado']
# (clave, nombre en la tabla); pct_no_vistos solo existe para los métodos con tabla Q
MEDIDAS = [('victoria', 'Victoria'), ('puntos', 'Puntos'), ('pasos', 'Pasos'), ('recompensa', 'Recompensa'),
           ('diferencia', 'Máximo − recompensa'), ('pct_no_vistos', '% pasos en estados no vistos')]


def cargar_mapas(config):
    """
    Los 11 mapas validados por mapas_variantes.py, generados con las mismas reglas y familias que el YAML.
    """
    with open(MAPAS_FILENAME, encoding='utf-8') as f:
        datos = json.load(f)
    assert datos['config']['entorno'] == config['entorno'] and datos['config']['mapas'] == config['mapas']
    mapas = datos['mapas']
    assert len(mapas) == 11 and all(m['jugable'] for m in mapas) and mapas[0]['nombre'] == 'control'
    for nombre in config['mapas_envenenada_inevitable']:
        assert nombre in [m['nombre'] for m in mapas], nombre
    return mapas


def cargar_json_final(metodo, config):
    """
    Los 10 JSON del experimento final de este método (results/ raíz), uno por semilla.
    """
    patron = os.path.join('results', 'train_' + metodo + '_nivel2_semilla1[0-9]_*.json')
    nombres = sorted(glob.glob(patron))
    assert len(nombres) == len(config['semillas']), (patron, nombres)
    resultados = []
    for nombre in nombres:
        with open(nombre, encoding='utf-8') as f:
            d = json.load(f)
        c = d['config']
        assert c['agente'] == metodo and 'subcarpeta' not in c, nombre
        # mismas reglas que el YAML de la prueba
        for clave in config['entorno']:
            assert c['entorno'][clave] == config['entorno'][clave], (nombre, clave)
        assert not c['entorno'].get('lava_mortal', False), nombre
        assert c['total_episodes_test'] == config['total_episodes_test'], nombre
        assert os.path.exists(model_filename(c)), model_filename(c)
        resultados.append((nombre, d))
    assert sorted(d['config']['semilla'] for _, d in resultados) == config['semillas'], metodo
    return resultados


def elegir_accion(agente, state, environment):
    """
    Aleatorio: acción al azar. Heurístico: su camino más corto. Q-learning, SARSA y Expected SARSA: voraz (ε = 0).
    """
    if isinstance(agente, Aleatorio):
        return environment.action_space.sample()
    if isinstance(agente, Heuristico):
        return agente.elegir_accion(state)
    clave = agente.clave_estado(state)
    # Sin leer q_table[clave] si no existe (el defaultdict crearía la entrada).
    # Un estado no visto vale Q = 0 en las 4 acciones, como con el defaultdict: argmax elige 0.
    q = agente.q_table[clave] if clave in agente.q_table else np.zeros(agente.action_size)
    return int(np.argmax(q))


def jugar_partida(agente, environment, maximo):
    """
    Una partida, como test() de los agentes (reset sin semilla), contando los pasos
    dados desde estados que no están en la tabla Q (solo agentes con tabla Q).
    """
    state, info = environment.reset()
    tabla = getattr(agente, 'q_table', None)
    pasos = 0
    no_vistos = 0
    total_reward = 0
    while True:
        if tabla is not None and agente.clave_estado(state) not in tabla:
            no_vistos += 1
        action = elegir_accion(agente, state, environment)
        state, reward, terminated, truncated, info = environment.step(action)
        total_reward += reward
        pasos += 1
        if terminated or truncated:
            break
    assert not info['lava']   # lava_mortal = False: la lava es pared
    if info['victoria']:
        final = 'victoria'
    elif terminated:
        final = 'meta_sin_umbral'
    else:
        final = 'tiempo_agotado'
    return {'victoria': int(info['victoria']), 'puntos': float(info['puntos']), 'pasos': pasos,
            'recompensa': float(total_reward), 'diferencia': float(maximo - total_reward), 'final': final,
            'pasos_no_vistos': no_vistos if tabla is not None else None,
            'pct_no_vistos': 100.0 * no_vistos / pasos if tabla is not None else None}


def crear_entorno(mapa, config, seed):
    """
    Semillas y entorno como test_referencia de buscador_train.py, pero con el mapa dado.
    """
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env_mapa(mapa, params=config['entorno'])
    environment.action_space.seed(seed)
    environment.reset(seed=seed)
    return environment


def evaluar_modelo(metodo, nombre_json, d, mapa, config):
    """
    total_episodes_test partidas voraces de un modelo en un mapa. Son deterministas:
    se comprueba que todas son iguales y se guarda la primera.
    """
    seed = d['config']['semilla']
    environment = crear_entorno(mapa['mapa'], config, seed)
    agente = AGENTES[metodo](environment=environment, params=d['config']['params'])
    agente.read_model(filename=model_filename(d['config']))
    partidas = [jugar_partida(agente, environment, mapa['maximo']) for _ in range(config['total_episodes_test'])]
    environment.close()
    assert all(p == partidas[0] for p in partidas), (metodo, seed, mapa['nombre'], 'partidas voraces distintas')
    return dict({'mapa': mapa['nombre'], 'metodo': metodo, 'semilla': seed, 'modelo': model_filename(d['config']),
                 'json': nombre_json}, **partidas[0])


def evaluar_referencia(ref, seed, mapa, config):
    """
    total_episodes_test partidas de un agente de referencia con la semilla dada (como test_referencia).
    Por semilla se guarda la media de cada medida sobre las partidas y la cuenta de cada final.
    """
    environment = crear_entorno(mapa['mapa'], config, seed)
    if ref == 'heuristico':
        agente = Heuristico(environment=environment, params={'mapa': mapa['mapa']})
    else:
        agente = Aleatorio(environment=environment)
    partidas = [jugar_partida(agente, environment, mapa['maximo']) for _ in range(config['total_episodes_test'])]
    environment.close()
    fila = {'mapa': mapa['nombre'], 'metodo': ref, 'semilla': seed, 'n_partidas': len(partidas),
            'recompensas': [p['recompensa'] for p in partidas]}
    for clave, _ in MEDIDAS[:-1]:
        fila[clave] = float(np.mean([p[clave] for p in partidas]))
    fila['pct_no_vistos'] = None
    fila['finales'] = {final: sum(p['final'] == final for p in partidas) for final in FINALES}
    return fila


def comprobar_control(por_modelo, referencias, jsons):
    """
    Mapa control: la recompensa de cada modelo = media de rewards_test de su JSON, y las
    referencias reproducen rewards_aleatorio y rewards_heuristico de los JSON (misma semilla).
    """
    filas = []
    for e in por_modelo:
        if e['mapa'] != 'control':
            continue
        d = jsons[(e['metodo'], e['semilla'])]
        media = float(np.mean(d['rewards_test']))
        ok = abs(e['recompensa'] - media) <= TOLERANCIA
        filas.append({'metodo': e['metodo'], 'semilla': e['semilla'], 'recompensa': e['recompensa'],
                      'media_rewards_test': media, 'coincide': bool(ok)})
        if not ok:
            print('NO COINCIDE:', e['metodo'], 'semilla', e['semilla'], 'recompensa', e['recompensa'],
                  'media rewards_test', media)
            sys.exit(1)
    for r in referencias:
        if r['mapa'] != 'control':
            continue
        for metodo in METODOS:
            guardadas = jsons[(metodo, r['semilla'])]['rewards_' + r['metodo']]
            if not np.allclose(r['recompensas'], guardadas, atol=TOLERANCIA, rtol=0):
                print('NO COINCIDE la referencia', r['metodo'], 'semilla', r['semilla'], 'con el JSON de', metodo)
                sys.exit(1)
    return filas


def resumir(filas):
    """
    Media ± desviación (ddof = 1) y mín-máx de cada medida sobre las filas (una por semilla,
    o por semilla y mapa en los grupos). Finales: cuenta de partidas.
    """
    resumen = {'n_valores': len(filas)}
    for clave, _ in MEDIDAS:
        valores = [f[clave] for f in filas]
        resumen[clave] = None if valores[0] is None else estadisticas(valores)
    if 'finales' in filas[0]:   # referencias: cuenta sobre todas sus partidas
        resumen['finales'] = {final: int(sum(f['finales'][final] for f in filas)) for final in FINALES}
        resumen['n_partidas'] = int(sum(f['n_partidas'] for f in filas))
    else:                       # modelos: una partida (voraz) por modelo
        resumen['finales'] = {final: int(sum(f['final'] == final for f in filas)) for final in FINALES}
        resumen['n_partidas'] = len(filas)
    return resumen


def grupos(mapas):
    """
    Grupos del resumen: control, familia A, familia B y familia B por k.
    """
    lista = [('control', ['control']), ('A', [m['nombre'] for m in mapas if m['familia'] == 'A']),
             ('B', [m['nombre'] for m in mapas if m['familia'] == 'B'])]
    for k in sorted(set(m['k'] for m in mapas if m['familia'] == 'B')):
        lista.append(('B k=%d' % k, [m['nombre'] for m in mapas if m['familia'] == 'B' and m['k'] == k]))
    return lista


def celda(estad, decimales=2):
    if estad is None:
        return '—'
    f = '%.' + str(decimales) + 'f'
    return (f + ' ± ' + f + ' [' + f + '-' + f + ']') % (estad['media'], estad['std'], estad['min'], estad['max'])


def celda_finales(r):
    return 'V %d · S %d · T %d (de %d)' % (r['finales']['victoria'], r['finales']['meta_sin_umbral'],
                                           r['finales']['tiempo_agotado'], r['n_partidas'])


def celdas_medidas(r):
    return [celda(r[clave]) for clave, _ in MEDIDAS[:-1]] + [celda_finales(r), celda(r['pct_no_vistos'], 1)]


CABECERA_MEDIDAS = [nombre for _, nombre in MEDIDAS[:-1]] + ['Finales', MEDIDAS[-1][1]]


def lineas_tablas(mapas, resumen_mapa, resumen_grupos, config):
    info = {m['nombre']: m for m in mapas}
    n = len(config['semillas'])
    lineas = ['# Prueba de generalización (Paso 31)', '',
              '- Modelos del experimento final (configs/final.yaml), sin reentrenar: 3 métodos x %d semillas (%s).'
              % (n, ', '.join(str(s) for s in config['semillas'])),
              '- Mapas: results/mapas_variantes.json (misma lava, inicio y meta; 8 monedas). Reglas: nivel %d, '
              'umbral %d, límite %d pasos, penalización por paso %s, lava como pared.'
              % (config['entorno']['nivel'], config['entorno']['umbral_puntos'], config['entorno']['limite_pasos'],
                 config['entorno']['penalizacion_paso']),
              '- Métodos con tabla Q: %d partidas voraces (ε = 0) por modelo y mapa, todas iguales; '
              'cada valor es la partida de un modelo y la estadística es entre las %d semillas.'
              % (config['total_episodes_test'], n),
              '- Aleatorio y heurístico: %d partidas por semilla (semillas y entorno como test_referencia); '
              'cada valor es la media de una semilla y la estadística es entre las %d semillas.'
              % (config['total_episodes_test'], n),
              '- Formato: media ± desviación (ddof = %d) [mín-máx]. Victoria: proporción (0-1). '
              'Finales: V victoria, S meta sin umbral, T tiempo agotado (nº de partidas).' % DDOF,
              '- % pasos en estados no vistos: pasos dados desde un estado que no está en la tabla Q '
              '(clave in q_table, sin leer q_table[clave]). No aplica a las referencias (—).',
              '- Envenenada inevitable (marcado con *): %s.' % ', '.join(config['mapas_envenenada_inevitable']),
              '- Solo descripción: sin comparaciones estadísticas.', '',
              'Tabla 1. Por mapa y método', '']
    filas = []
    for m in mapas:
        nombre = m['nombre'] + (' *' if m['nombre'] in config['mapas_envenenada_inevitable'] else '')
        for metodo in METODOS + REFERENCIAS:
            r = resumen_mapa[(m['nombre'], metodo)]
            filas.append([nombre, '%d/8' % m['marcas_misma_casilla'], '%g' % m['maximo'], NOMBRES[metodo]]
                         + celdas_medidas(r))
    lineas += lineas_tabla_md(['Mapa', 'Marcas en la misma casilla', 'Máximo', 'Método'] + CABECERA_MEDIDAS, filas)
    titulos = {'todos': 'Tabla 2. Resumen por familia y por k, con los 11 mapas',
               'sin_envenenada_inevitable': 'Tabla 3. Resumen por familia y por k, sin %s (envenenada inevitable)'
                                            % ' ni '.join(config['mapas_envenenada_inevitable'])}
    for version in ['todos', 'sin_envenenada_inevitable']:
        lineas += ['', titulos[version],
                   'Cada valor es un modelo (o una semilla de referencia) en un mapa: n = mapas x %d.' % n, '']
        filas = []
        for grupo, nombres, metodo, r in resumen_grupos[version]:
            marcas = ', '.join('%d' % info[x]['marcas_misma_casilla'] for x in nombres)
            filas.append([grupo, ', '.join(nombres), marcas, NOMBRES[metodo], '%d' % r['n_valores']]
                         + celdas_medidas(r))
        lineas += lineas_tabla_md(['Grupo', 'Mapas', 'Marcas en la misma casilla', 'Método', 'n']
                                  + CABECERA_MEDIDAS, filas)
    return lineas


def generalizacion(config_file):
    t0 = time.time()
    config = read_config(config_file)
    mapas = cargar_mapas(config)
    jsons = {}
    por_modelo = []
    for metodo in METODOS:
        for nombre_json, d in cargar_json_final(metodo, config):
            jsons[(metodo, d['config']['semilla'])] = d
            for mapa in mapas:
                por_modelo.append(evaluar_modelo(metodo, nombre_json, d, mapa, config))
        print('Evaluado', NOMBRES[metodo], '(%.1f s)' % (time.time() - t0))
    referencias = [evaluar_referencia(ref, seed, mapa, config)
                   for ref in REFERENCIAS for seed in config['semillas'] for mapa in mapas]
    print('Evaluadas las referencias (%.1f s)' % (time.time() - t0))

    control = comprobar_control(por_modelo, referencias, jsons)
    print('Comprobación OK: en el mapa control, la recompensa de los %d modelos es la media de rewards_test '
          'de su JSON, y aleatorio y heurístico reproducen rewards_aleatorio y rewards_heuristico.' % len(control))

    todas = por_modelo + referencias
    resumen_mapa = {}
    for m in mapas:
        for metodo in METODOS + REFERENCIAS:
            resumen_mapa[(m['nombre'], metodo)] = resumir(
                [f for f in todas if f['mapa'] == m['nombre'] and f['metodo'] == metodo])
    resumen_grupos = {'todos': [], 'sin_envenenada_inevitable': []}
    for version in resumen_grupos:
        for grupo, nombres in grupos(mapas):
            if version == 'sin_envenenada_inevitable':
                nombres = [x for x in nombres if x not in config['mapas_envenenada_inevitable']]
            for metodo in METODOS + REFERENCIAS:
                r = resumir([f for f in todas if f['mapa'] in nombres and f['metodo'] == metodo])
                resumen_grupos[version].append((grupo, nombres, metodo, r))
    tiempo = time.time() - t0

    lineas = lineas_tablas(mapas, resumen_mapa, resumen_grupos, config)
    lineas += ['', 'Tiempo del script: %.1f s.' % tiempo]
    with open(SALIDA_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lineas) + '\n')
    salida = {
        'config': config,
        'mapas': [{'nombre': m['nombre'], 'familia': m['familia'], 'k': m['k'], 'maximo': m['maximo'],
                   'marcas_misma_casilla': m['marcas_misma_casilla'],
                   'envenenada_inevitable': m['nombre'] in config['mapas_envenenada_inevitable']} for m in mapas],
        'comprobacion_control': control,
        'por_modelo': por_modelo,
        'referencias_por_semilla': referencias,
        'resumen_mapa': [dict({'mapa': mapa, 'metodo': metodo}, **r) for (mapa, metodo), r in resumen_mapa.items()],
        'resumen_grupos': {version: [dict({'grupo': g, 'mapas': nombres, 'metodo': metodo}, **r)
                                     for g, nombres, metodo, r in filas]
                           for version, filas in resumen_grupos.items()},
        'ddof': DDOF,
        'tiempo_s': tiempo,
    }
    with open(SALIDA_JSON, 'w', encoding='utf-8') as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    print('\n'.join(lineas))
    print('Guardado en', SALIDA_JSON, 'y', SALIDA_MD)


if __name__ == "__main__":
    # uso: python -m scripts.evaluacion_scripts.buscador_generalizacion [configs/generalizacion.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'generalizacion.yaml')
    generalizacion(config_file)
