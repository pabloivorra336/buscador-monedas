"""
Mapas para la prueba de generalización (Paso 31).
Misma lava, inicio y meta que MAPA (entorno/mapa.py); solo cambian las monedas (siempre 8).
    Control: el mapa original.
    Familia A: se barajan los tipos entre las 8 casillas que ya tienen moneda.
    Familia B: se mueven k monedas (con su tipo) a casillas libres ('.' del mapa original).
Los mapas se generan con semilla fija (configs/generalizacion.yaml). Cada mapa se valida con
la búsqueda exacta de optimo_exacto.py y con su ruta óptima jugada en el entorno real.
Si no es jugable (máximo < 15 o la ruta óptima no da victoria) o repite un mapa ya generado,
se descarta y se prueba con la semilla siguiente.
"""
import os
import sys
import json
import random
import mo_gymnasium as mo_gym
import scripts.evaluacion_scripts.optimo_exacto as oe
from entorno.mapa import MAPA, mapa_a_maze
from entorno.buscador_env import BuscadorWrapper
from scripts.entrenar_scripts.buscador_train import read_config

MAPAS_FILENAME = os.path.join('results', 'mapas_variantes.json')
LETRAS_MONEDA = 'OCV'


def casillas(mapa, letras):
    """
    Casillas (fila, columna) del mapa cuya letra está en letras, por filas.
    """
    return [(f, c) for f in range(len(mapa)) for c in range(len(mapa[0])) if mapa[f][c] in letras]


def orden_marcas(mapa):
    """
    Casillas con moneda en el orden de las marcas de la observación de Four Room: por (columna, fila).
    """
    return sorted(casillas(mapa, LETRAS_MONEDA), key=lambda casilla: (casilla[1], casilla[0]))


def poner(mapa, cambios):
    """
    Copia del mapa con las letras cambiadas (cambios: {casilla: letra}).
    """
    filas = [list(fila) for fila in mapa]
    for (f, c), letra in cambios.items():
        filas[f][c] = letra
    return [''.join(fila) for fila in filas]


def variante_a(rng):
    """
    Familia A: baraja los tipos (O, C, V) entre las 8 casillas que ya tienen moneda.
    """
    monedas = casillas(MAPA, LETRAS_MONEDA)
    tipos = [MAPA[f][c] for f, c in monedas]
    rng.shuffle(tipos)
    mapa = poner(MAPA, dict(zip(monedas, tipos)))
    cambios = ['%s (%d,%d) -> %s' % (MAPA[f][c], f, c, mapa[f][c]) for f, c in monedas if mapa[f][c] != MAPA[f][c]]
    return mapa, cambios


def variante_b(rng, k):
    """
    Familia B: elige k monedas al azar y las mueve (con su tipo) a k casillas libres al azar.
    Libres: '.' del mapa original (no son lava, inicio, meta ni casilla con moneda).
    """
    monedas = casillas(MAPA, LETRAS_MONEDA)
    libres = casillas(MAPA, '.')
    origenes = rng.sample(monedas, k)
    destinos = rng.sample(libres, k)
    nuevas = {o: '.' for o in origenes}
    nuevas.update({d: MAPA[o[0]][o[1]] for o, d in zip(origenes, destinos)})
    mapa = poner(MAPA, nuevas)
    cambios = ['%s (%d,%d) -> (%d,%d)' % (MAPA[o[0]][o[1]], o[0], o[1], d[0], d[1]) for o, d in zip(origenes, destinos)]
    return mapa, cambios


def make_env_mapa(mapa, params={}, render_mode=None):
    """
    Igual que make_env de entorno/buscador_env.py, pero con el mapa que se pasa
    (make_env siempre usa MAPA y no se modifica). El wrapper es el mismo.
    """
    nivel = params.get('nivel', 1)
    limite_pasos = params.get('limite_pasos', 200 if nivel == 1 else 50)
    environment = mo_gym.make("four-room-v0", maze=mapa_a_maze(mapa), max_episode_steps=limite_pasos)
    return BuscadorWrapper(environment, params=params, render_mode=render_mode)


def usar_mapa_en_optimo(mapa):
    """
    optimo_exacto.py no admite un mapa como parámetro: sus funciones (bfs, mover, puntos,
    ruta_con_recompensas) leen las variables globales del módulo (MAPA, MONEDAS, ...).
    Para usarlo SIN modificarlo, aquí se reasignan esas variables globales con el mapa nuevo.
    Inicio, meta y tamaño no cambian (misma lava), pero se recalculan igual.
    """
    oe.MAPA = mapa
    oe.FILAS, oe.COLUMNAS = len(mapa), len(mapa[0])
    oe.INICIO = casillas(mapa, 'I')[0]
    oe.META = casillas(mapa, 'M')[0]
    oe.MONEDAS = orden_marcas(mapa)
    oe.SUELO = [(f, c) for f in range(oe.FILAS) for c in range(oe.COLUMNAS) if mapa[f][c] != 'L']


def jugar_ruta_mapa(ruta, mapa, params):
    """
    Como jugar_ruta de entorno/buscador_env.py, pero en el mapa dado y sin assert:
    devuelve también si cada recompensa coincide con la esperada y el tamaño de la observación.
    """
    environment = make_env_mapa(mapa, params=params)
    state, info = environment.reset(seed=0)
    tam_obs = len(state)
    total_reward = 0
    recompensas_ok = True
    for i, (action, reward_esperada) in enumerate(ruta):
        state, reward, terminated, truncated, info = environment.step(action)
        total_reward += reward
        recompensas_ok = recompensas_ok and reward == reward_esperada
        if (terminated or truncated) and i < len(ruta) - 1:
            recompensas_ok = False
            break
    environment.close()
    return total_reward, terminated, truncated, info['puntos'], info['victoria'], recompensas_ok, tam_obs


def validar_mapa(mapa, params):
    """
    Máximo exacto del mapa (BFS de optimo_exacto.py) y su ruta óptima jugada en el entorno real.
    Jugable: máximo >= umbral + recompensa de meta (15) y la ruta óptima da victoria con esa recompensa.
    """
    usar_mapa_en_optimo(mapa)
    try:
        pasos, anterior = oe.bfs()
        # mismo cálculo que el bloque principal de optimo_exacto.py (meta en <= 50 pasos)
        combinaciones = []
        for e in pasos:
            if e[0] == oe.META and pasos[e] <= oe.LIMITE_PASOS:
                p = oe.puntos(e[1])
                r = p + (oe.RECOMPENSA_META if p >= oe.UMBRAL_PUNTOS else oe.RECOMPENSA_META_SIN_UMBRAL)
                combinaciones.append((r, pasos[e], e))
        maximo = max(r for r, _, _ in combinaciones)
        _, n_pasos, final = min([x for x in combinaciones if x[0] == maximo], key=lambda x: x[1])
        acciones = oe.reconstruir_ruta(anterior, final)
        puntos_ruta = oe.puntos(final[1])
        ruta = oe.ruta_con_recompensas(acciones, puntos_ruta)
        monedas_ruta = ['%s (%d,%d)' % (mapa[f][c], f, c) for (f, c), flag in zip(oe.MONEDAS, final[1]) if flag]
    finally:
        usar_mapa_en_optimo(MAPA)   # se deja optimo_exacto como estaba
    total, terminated, truncated, puntos_env, victoria, recompensas_ok, tam_obs = jugar_ruta_mapa(ruta, mapa, params)
    jugable = (maximo >= oe.UMBRAL_PUNTOS + oe.RECOMPENSA_META and terminated and victoria and recompensas_ok
               and total == maximo and puntos_env == puntos_ruta)
    return {'maximo': maximo, 'pasos_minimos': n_pasos, 'puntos': puntos_ruta, 'monedas_cogidas': monedas_ruta,
            'acciones': acciones, 'recompensa_entorno': total, 'victoria_entorno': victoria,
            'recompensas_ok': recompensas_ok, 'tam_obs': tam_obs, 'jugable': bool(jugable)}


def generar_mapas(config):
    """
    Control + familia A + familia B. Devuelve los mapas válidos y los intentos descartados.
    """
    params = config['entorno']
    # las reglas de optimo_exacto.py deben ser las del YAML
    for clave in ['nivel', 'limite_pasos', 'umbral_puntos']:
        assert params[clave] == oe.PARAMS[clave], clave
    assert params.get('penalizacion_paso', 0) == 0 and not params.get('lava_mortal', False)

    marcas_original = orden_marcas(MAPA)
    control = validar_mapa(MAPA, params)
    # el control debe reproducir el máximo conocido (results/optimo_exacto.json)
    with open(os.path.join('results', 'optimo_exacto.json'), encoding='utf-8') as f:
        assert control['maximo'] == json.load(f)['maximo'] and control['jugable'] and control['tam_obs'] == 10
    mapas = [dict({'nombre': 'control', 'familia': 'control', 'k': 0, 'semilla': None, 'cambios': [],
                   'mapa': MAPA, 'marcas_misma_casilla': 8}, **control)]
    descartados = []

    semilla = config['mapas']['semilla_mapas']
    pedidos = [('A', None, i + 1) for i in range(config['mapas']['familia_a'])]
    pedidos += [('B', k, i + 1) for k in config['mapas']['familia_b']['k']
                for i in range(config['mapas']['familia_b']['mapas_por_k'])]
    for familia, k, i in pedidos:
        nombre = 'A%d' % i if familia == 'A' else 'B_k%d_%d' % (k, i)
        while True:
            rng = random.Random(semilla)
            mapa, cambios = variante_a(rng) if familia == 'A' else variante_b(rng, k)
            semilla_usada = semilla
            semilla += 1
            if any(mapa == m['mapa'] for m in mapas):
                descartados.append({'nombre': nombre, 'semilla': semilla_usada, 'motivo': 'repite un mapa ya generado'})
                continue
            validacion = validar_mapa(mapa, params)
            if not validacion['jugable'] or validacion['tam_obs'] != 10:
                descartados.append({'nombre': nombre, 'semilla': semilla_usada, 'motivo': 'no jugable',
                                    'maximo': validacion['maximo'], 'mapa': mapa})
                continue
            break
        # marcas que siguen señalando la misma casilla que en el original
        misma = sum(a == b for a, b in zip(orden_marcas(mapa), marcas_original))
        mapas.append(dict({'nombre': nombre, 'familia': familia, 'k': k, 'semilla': semilla_usada,
                           'cambios': cambios, 'mapa': mapa, 'marcas_misma_casilla': misma}, **validacion))
    return mapas, descartados


def dibujar(mapa):
    """
    Original y nuevo lado a lado; '*' marca las filas que cambian.
    """
    lineas = ['      original  nuevo']
    for f, (a, b) in enumerate(zip(MAPA, mapa)):
        lineas.append('  %2d  %s    %s %s' % (f, a, b, '*' if a != b else ''))
    return '\n'.join(lineas)


if __name__ == "__main__":
    # uso: python -m scripts.evaluacion_scripts.mapas_variantes [configs/generalizacion.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'generalizacion.yaml')
    config = read_config(config_file)
    mapas, descartados = generar_mapas(config)
    for m in mapas:
        print('=' * 60)
        print('%s | familia %s | k %s | semilla %s' % (m['nombre'], m['familia'], m['k'], m['semilla']))
        print('Cambios:', '; '.join(m['cambios']) or 'ninguno')
        print(dibujar(m['mapa']))
        print('Máximo exacto: %.1f | pasos mínimos %d | puntos %.0f | monedas: %s'
              % (m['maximo'], m['pasos_minimos'], m['puntos'], ', '.join(m['monedas_cogidas'])))
        print('Entorno real: recompensa %.1f, victoria %s, recompensas por paso OK %s, observación de %d'
              % (m['recompensa_entorno'], m['victoria_entorno'], m['recompensas_ok'], m['tam_obs']))
        print('Marcas que señalan la misma casilla que en el original: %d/8' % m['marcas_misma_casilla'])
        print('Validación:', 'OK' if m['jugable'] else 'FALLA')
    print('=' * 60)
    print('Descartados:', len(descartados))
    for d in descartados:
        print('  ', d['nombre'], 'semilla', d['semilla'], '->', d['motivo'], d.get('maximo', ''))
    os.makedirs('results', exist_ok=True)
    with open(MAPAS_FILENAME, 'w', encoding='utf-8') as f:
        json.dump({'config': config, 'mapas': mapas, 'descartados': descartados}, f, indent=2, ensure_ascii=False)
    print('Guardado en', MAPAS_FILENAME)
