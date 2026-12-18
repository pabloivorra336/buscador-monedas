import os
import json
from collections import deque
from entorno.mapa import MAPA, VALORES_MONEDAS, LETRA_FOUR_ROOM
from entorno.buscador_env import jugar_ruta, make_env

# Búsqueda exacta del máximo de recompensa del nivel 2:
# umbral 5, límite 50 pasos, lava como muro y sin penalización por paso.
# Estado = (fila, columna, monedas cogidas). Las acciones son deterministas,
# así que una búsqueda en anchura (BFS) da el mínimo de pasos para llegar a cada estado.
PARAMS = {'nivel': 2, 'umbral_puntos': 5, 'limite_pasos': 50}
LIMITE_PASOS = PARAMS['limite_pasos']
# Las reglas se leen del wrapper y de entorno/mapa.py (no se copian a mano)
_wrapper = make_env(params=PARAMS)
UMBRAL_PUNTOS = _wrapper.umbral_puntos
RECOMPENSA_META = _wrapper.recompensa_meta
RECOMPENSA_META_SIN_UMBRAL = _wrapper.recompensa_meta_sin_umbral
RECOMPENSA_TIEMPO = _wrapper.recompensa_tiempo
_wrapper.close()
# valor de cada letra: O -> objeto 1 -> VALORES_MONEDAS[0], C -> 2 -> [1], V -> 3 -> [2]
VALOR = {letra: float(VALORES_MONEDAS[int(LETRA_FOUR_ROOM[letra]) - 1]) for letra in 'OCV'}
# 0 izquierda, 1 arriba, 2 derecha, 3 abajo (como en Four Room)
MOVIMIENTOS = {0: (0, -1), 1: (-1, 0), 2: (0, 1), 3: (1, 0)}

FILAS, COLUMNAS = len(MAPA), len(MAPA[0])
INICIO = [(f, c) for f in range(FILAS) for c in range(COLUMNAS) if MAPA[f][c] == 'I'][0]
META = [(f, c) for f in range(FILAS) for c in range(COLUMNAS) if MAPA[f][c] == 'M'][0]
# monedas en el orden de Four Room: por (columna, fila)
MONEDAS = sorted([(f, c) for f in range(FILAS) for c in range(COLUMNAS) if MAPA[f][c] in VALOR],
                 key=lambda casilla: (casilla[1], casilla[0]))
SUELO = [(f, c) for f in range(FILAS) for c in range(COLUMNAS) if MAPA[f][c] != 'L']


def mover(casilla, action):
    """
    Casilla tras la acción. Si choca con lava o con el borde, se queda donde está.
    """
    f = casilla[0] + MOVIMIENTOS[action][0]
    c = casilla[1] + MOVIMIENTOS[action][1]
    if f < 0 or f >= FILAS or c < 0 or c >= COLUMNAS or MAPA[f][c] == 'L':
        return casilla
    return (f, c)


def puntos(cogidas):
    """
    Suma de las monedas cogidas (cogidas es una tupla de 0/1 en el orden de MONEDAS).
    """
    return sum(VALOR[MAPA[f][c]] for (f, c), flag in zip(MONEDAS, cogidas) if flag)


def bfs():
    """
    BFS desde el inicio. La meta es final: se guarda pero no se expande.
    Devuelve el mínimo de pasos y el estado anterior (con su acción) de cada estado.
    """
    inicial = (INICIO, tuple([0] * len(MONEDAS)))
    pasos = {inicial: 0}
    anterior = {inicial: None}
    cola = deque([inicial])
    while cola:
        estado = cola.popleft()
        casilla, cogidas = estado
        if casilla == META:
            continue
        for action in MOVIMIENTOS:
            nueva = mover(casilla, action)
            nuevas_cogidas = list(cogidas)
            if nueva in MONEDAS:
                nuevas_cogidas[MONEDAS.index(nueva)] = 1
            siguiente = (nueva, tuple(nuevas_cogidas))
            if siguiente not in pasos:
                pasos[siguiente] = pasos[estado] + 1
                anterior[siguiente] = (estado, action)
                cola.append(siguiente)
    return pasos, anterior


def reconstruir_ruta(anterior, final):
    """
    Lista de acciones desde el inicio hasta el estado final.
    """
    acciones = []
    estado = final
    while anterior[estado] is not None:
        estado, action = anterior[estado]
        acciones.append(action)
    return acciones[::-1]


def ruta_con_recompensas(acciones, puntos_ruta):
    """
    Añade a cada acción la recompensa esperada (formato de jugar_ruta).
    puntos_ruta: puntos con los que llega a la meta.
    """
    ruta = []
    casilla = INICIO
    cogidas = set()
    for i, action in enumerate(acciones):
        casilla = mover(casilla, action)
        if i == len(acciones) - 1:
            # último paso: la meta
            reward = RECOMPENSA_META if puntos_ruta >= UMBRAL_PUNTOS else RECOMPENSA_META_SIN_UMBRAL
        elif casilla in MONEDAS and casilla not in cogidas:
            cogidas.add(casilla)
            reward = VALOR[MAPA[casilla[0]][casilla[1]]]
        else:
            reward = 0.0
        ruta.append((action, reward))
    return ruta


def validar_con_entorno(pasos, anterior):
    """
    Validación cruzada del modelo de la BFS con el entorno real (make_env, nivel 2).
    Para cada estado alcanzable en <= LIMITE_PASOS - 1 pasos (sin la meta) y cada acción:
    juega en el entorno la ruta de la BFS hasta ese estado, da la acción y compara
    la observación, la recompensa, terminated y truncated con lo que predice el modelo.
    Devuelve los contadores de cobertura de cada caso.
    """
    contadores = {'choque_lava': 0, 'choque_borde': 0, 'envenenada': 0,
                  'meta_con_umbral': 0, 'meta_sin_umbral': 0, 'tiempo_agotado': 0}
    transiciones = 0
    environment = make_env(params=PARAMS)
    estados = [e for e in pasos if e[0] != META and pasos[e] <= LIMITE_PASOS - 1]
    for estado in estados:
        casilla, cogidas = estado
        acciones = reconstruir_ruta(anterior, estado)
        for action in MOVIMIENTOS:
            # 1) entorno real: ruta hasta el estado y luego la acción
            environment.reset(seed=0)
            for a in acciones:
                obs, reward, terminated, truncated, info = environment.step(a)
                assert not (terminated or truncated)
            obs, reward, terminated, truncated, info = environment.step(action)

            # 2) modelo de la BFS
            nueva = mover(casilla, action)
            nuevas_cogidas = list(cogidas)
            reward_modelo = 0.0
            if nueva in MONEDAS and not cogidas[MONEDAS.index(nueva)]:
                nuevas_cogidas[MONEDAS.index(nueva)] = 1
                reward_modelo = VALOR[MAPA[nueva[0]][nueva[1]]]
            terminated_modelo = nueva == META
            truncated_modelo = pasos[estado] + 1 == LIMITE_PASOS
            if terminated_modelo:
                reward_modelo = RECOMPENSA_META if puntos(cogidas) >= UMBRAL_PUNTOS else RECOMPENSA_META_SIN_UMBRAL
            elif truncated_modelo:
                reward_modelo += RECOMPENSA_TIEMPO

            # 3) comparación
            obs_modelo = [nueva[0], nueva[1]] + nuevas_cogidas
            assert list(obs) == obs_modelo, (estado, action, list(obs), obs_modelo)
            assert reward == reward_modelo, (estado, action, reward, reward_modelo)
            assert terminated == terminated_modelo, (estado, action)
            assert truncated == truncated_modelo, (estado, action)
            transiciones += 1

            # 4) cobertura: qué caso se ha comprobado
            f = casilla[0] + MOVIMIENTOS[action][0]
            c = casilla[1] + MOVIMIENTOS[action][1]
            if f < 0 or f >= FILAS or c < 0 or c >= COLUMNAS:
                contadores['choque_borde'] += 1
            elif MAPA[f][c] == 'L':
                contadores['choque_lava'] += 1
            if nueva in MONEDAS and not cogidas[MONEDAS.index(nueva)] and MAPA[nueva[0]][nueva[1]] == 'V':
                contadores['envenenada'] += 1
            if terminated_modelo:
                if puntos(cogidas) >= UMBRAL_PUNTOS:
                    contadores['meta_con_umbral'] += 1
                else:
                    contadores['meta_sin_umbral'] += 1
            elif truncated_modelo:
                contadores['tiempo_agotado'] += 1
    environment.close()
    # cada caso se ha comprobado al menos una vez
    for clave in contadores:
        assert contadores[clave] > 0, 'Caso sin cubrir: ' + clave
    return len(estados), transiciones, contadores


if __name__ == "__main__":
    pasos, anterior = bfs()

    # Validación cruzada del modelo con el entorno real
    n_estados, transiciones, contadores = validar_con_entorno(pasos, anterior)
    print('Validación cruzada con el entorno real: %d estados x 4 acciones = %d transiciones, todas OK'
          % (n_estados, transiciones))
    print('Cobertura:')
    for clave in contadores:
        print('  %6d  %s' % (contadores[clave], clave))

    # Estados alcanzables (cuatro definiciones)
    sin_meta = [e for e in pasos if e[0] != META]
    meta = [e for e in pasos if e[0] == META]
    sin_meta_50 = [e for e in sin_meta if pasos[e] <= LIMITE_PASOS]
    # casillas que no son lava ni meta x combinaciones de monedas (comparable con la cifra principal)
    teoricos = (len(SUELO) - 1) * 2 ** len(MONEDAS)
    alcanzables = {
        'principal_sin_meta_sin_limite': len(sin_meta),
        'meta': len(meta),
        'con_meta_sin_limite': len(pasos),
        'sin_meta_limite_50': len(sin_meta_50),
        'teoricos': teoricos,
    }
    definiciones = {
        'principal_sin_meta_sin_limite': 'estados (casilla, monedas cogidas) alcanzables desde el inicio, '
                                         'sin contar la meta y sin límite de pasos',
        'meta': 'estados de meta alcanzables (casilla meta con cada combinación de monedas posible), '
                'sin límite de pasos',
        'con_meta_sin_limite': 'suma de los dos anteriores: alcanzables contando la meta, sin límite de pasos '
                               '(cifra antigua)',
        'sin_meta_limite_50': 'estados alcanzables en 50 pasos como máximo, sin contar la meta',
        'teoricos': 'cota teórica sin la meta: %d casillas que no son lava ni meta x 2^%d combinaciones '
                    'de monedas (comparable con la cifra principal)' % (len(SUELO) - 1, len(MONEDAS)),
    }

    # Recompensa de cada combinación de monedas que llega a la meta en <= 50 pasos
    combinaciones = []
    for e in meta:
        if pasos[e] <= LIMITE_PASOS:
            p = puntos(e[1])
            r = p + (RECOMPENSA_META if p >= UMBRAL_PUNTOS else RECOMPENSA_META_SIN_UMBRAL)
            combinaciones.append((r, pasos[e], e))
    maximo = max(r for r, _, _ in combinaciones)
    mejores = [(r, n, e) for r, n, e in combinaciones if r == maximo]
    # sin llegar a la meta: como mucho todas las monedas buenas - 10
    cota_sin_meta = sum(VALOR[MAPA[f][c]] for f, c in MONEDAS if VALOR[MAPA[f][c]] > 0) + RECOMPENSA_TIEMPO

    # Ruta óptima (la más corta de la mejor combinación), comprobada en el entorno real
    _, n_pasos, final = min(mejores, key=lambda x: x[1])
    acciones = reconstruir_ruta(anterior, final)
    puntos_ruta = puntos(final[1])
    ruta = ruta_con_recompensas(acciones, puntos_ruta)
    total, terminated, truncated, puntos_env, victoria = jugar_ruta(ruta, PARAMS)
    assert terminated and victoria and total == maximo and puntos_env == puntos_ruta

    monedas_cogidas = ['%s (%d,%d)' % (MAPA[f][c], f, c) for (f, c), flag in zip(MONEDAS, final[1]) if flag]

    print('Búsqueda exacta (BFS): nivel 2, umbral %d, límite %d pasos, lava como muro, sin penalización'
          % (UMBRAL_PUNTOS, LIMITE_PASOS))
    print('Estados alcanzables:')
    for clave in alcanzables:
        print('  %6d  %s' % (alcanzables[clave], definiciones[clave]))
    print('Combinaciones de monedas que llegan a la meta en <= %d pasos: %d' % (LIMITE_PASOS, len(combinaciones)))
    print('Máximo de recompensa:', maximo)
    print('Combinaciones de monedas con el máximo:', len(mejores),
          '(única combinación de monedas)' if len(mejores) == 1 else '')
    print('Monedas cogidas:', ', '.join(monedas_cogidas), '| Puntos:', puntos_ruta)
    print('Pasos mínimos con esa combinación:', n_pasos)
    print('Acciones (0 izq, 1 arriba, 2 der, 3 abajo):', ''.join(str(a) for a in acciones))
    print('Comprobado en el entorno real: recompensa %.1f, victoria %s' % (total, victoria))
    print('Sin llegar a la meta, la recompensa es como mucho %.1f' % cota_sin_meta)
    print('Top 5 combinaciones (recompensa, pasos mínimos, monedas):')
    for r, n, e in sorted(combinaciones, key=lambda x: (-x[0], x[1]))[:5]:
        print('  %5.1f  %2d  %s' % (r, n, ', '.join('%s (%d,%d)' % (MAPA[f][c], f, c)
                                                   for (f, c), flag in zip(MONEDAS, e[1]) if flag)))

    # (b) Máximo de recompensa SIN límite de pasos: todas las combinaciones que llegan a la meta
    def_sin_limite = ('máximo de recompensa entre todas las combinaciones de monedas que llegan a la meta, '
                      'sin límite de pasos (umbral 5, lava como muro, sin penalización por paso)')
    combinaciones_sl = []
    for e in meta:
        p = puntos(e[1])
        r = p + (RECOMPENSA_META if p >= UMBRAL_PUNTOS else RECOMPENSA_META_SIN_UMBRAL)
        combinaciones_sl.append((r, pasos[e], e))
    maximo_sl = max(r for r, _, _ in combinaciones_sl)
    mejores_sl = [(r, n, e) for r, n, e in combinaciones_sl if r == maximo_sl]
    _, n_pasos_sl, final_sl = min(mejores_sl, key=lambda x: x[1])
    acciones_sl = reconstruir_ruta(anterior, final_sl)
    puntos_sl = puntos(final_sl[1])
    # make_env admite limite_pasos: se juega con límite n_pasos + 1 para que TimeLimit no corte
    params_sl = dict(PARAMS, limite_pasos=n_pasos_sl + 1)
    total_sl, terminated, truncated, puntos_env, victoria = jugar_ruta(
        ruta_con_recompensas(acciones_sl, puntos_sl), params_sl)
    assert terminated and not truncated and victoria and total_sl == maximo_sl and puntos_env == puntos_sl
    monedas_sl = ['%s (%d,%d)' % (MAPA[f][c], f, c) for (f, c), flag in zip(MONEDAS, final_sl[1]) if flag]

    print('(b) Definición:', def_sin_limite)
    print('    Máximo de recompensa sin límite:', maximo_sl, '| Combinaciones con el máximo:', len(mejores_sl))
    print('    Monedas cogidas:', ', '.join(monedas_sl), '| Puntos:', puntos_sl, '| Pasos mínimos:', n_pasos_sl)
    print('    Acciones:', ''.join(str(a) for a in acciones_sl))
    print('    Comprobado en el entorno real con límite %d: recompensa %.1f, victoria %s'
          % (params_sl['limite_pasos'], total_sl, victoria))

    # (c) Camino más corto a la meta (en pasos), con cualquier combinación de monedas
    def_corto = ('mínimo de pasos desde el inicio hasta la meta, con las monedas que pise ese camino '
                 '(nivel 2, umbral 5, límite 50, lava como muro, sin penalización por paso)')
    n_corto = min(pasos[e] for e in meta)
    caminos_cortos = []
    for e in meta:
        if pasos[e] == n_corto:
            p = puntos(e[1])
            r = p + (RECOMPENSA_META if p >= UMBRAL_PUNTOS else RECOMPENSA_META_SIN_UMBRAL)
            acciones_c = reconstruir_ruta(anterior, e)
            # se juega en el entorno real (24 < 50, cabe en el límite normal)
            total_c, terminated, truncated, puntos_env, victoria = jugar_ruta(
                ruta_con_recompensas(acciones_c, p), PARAMS)
            assert terminated and total_c == r and puntos_env == p
            caminos_cortos.append({
                'monedas_cogidas': ['%s (%d,%d)' % (MAPA[f][c], f, c)
                                    for (f, c), flag in zip(MONEDAS, e[1]) if flag],
                'puntos': p,
                'recompensa': r,
                'victoria': victoria,
                'acciones': acciones_c,
            })

    print('(c) Definición:', def_corto)
    print('    Camino más corto a la meta:', n_corto, 'pasos | Combinaciones de monedas con ese mínimo:',
          len(caminos_cortos))
    for camino in caminos_cortos:
        print('    Monedas:', ', '.join(camino['monedas_cogidas']) or 'ninguna', '| Puntos:', camino['puntos'],
              '| Recompensa:', camino['recompensa'], '| Victoria:', camino['victoria'],
              '| Acciones:', ''.join(str(a) for a in camino['acciones']))
    print('    Comprobado en el entorno real (límite 50)')

    resultados = {
        'configuracion': {'nivel': 2, 'umbral_puntos': UMBRAL_PUNTOS, 'limite_pasos': LIMITE_PASOS,
                          'lava_mortal': False, 'penalizacion_paso': 0.0},
        'alcanzables': alcanzables,
        'definiciones': definiciones,
        'combinaciones_meta_limite_50': len(combinaciones),
        'maximo': maximo,
        'combinaciones_con_maximo': len(mejores),
        'monedas_cogidas': monedas_cogidas,
        'puntos': puntos_ruta,
        'pasos_minimos': n_pasos,
        'acciones': acciones,
        'comprobado_en_entorno': True,
        'validacion_cruzada': {'estados': n_estados, 'transiciones': transiciones, 'cobertura': contadores},
        'cota_sin_meta': cota_sin_meta,
        'maximo_sin_limite': {
            'definicion': def_sin_limite,
            'maximo': maximo_sl,
            'combinaciones_con_maximo': len(mejores_sl),
            'monedas_cogidas': monedas_sl,
            'puntos': puntos_sl,
            'pasos_minimos': n_pasos_sl,
            'acciones': acciones_sl,
            'comprobado_en_entorno': True,
            'limite_pasos_validacion': params_sl['limite_pasos'],
        },
        'camino_mas_corto': {
            'definicion': def_corto,
            'pasos': n_corto,
            'caminos': caminos_cortos,
            'comprobado_en_entorno': True,
        },
    }
    with open(os.path.join('results', 'optimo_exacto.json'), 'w', encoding='utf-8') as f:
        json.dump(resultados, f, indent=4, ensure_ascii=False)
    print('Guardado en', os.path.join('results', 'optimo_exacto.json'))
