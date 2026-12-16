import os
import json
from collections import deque
from entorno.mapa import MAPA
from entorno.buscador_env import jugar_ruta

# Búsqueda exacta del máximo de recompensa del nivel 2:
# umbral 5, límite 50 pasos, lava como muro y sin penalización por paso.
# Estado = (fila, columna, monedas cogidas). Las acciones son deterministas,
# así que una búsqueda en anchura (BFS) da el mínimo de pasos para llegar a cada estado.
UMBRAL_PUNTOS = 5
LIMITE_PASOS = 50
RECOMPENSA_META = 10.0
RECOMPENSA_META_SIN_UMBRAL = -5.0
RECOMPENSA_TIEMPO = -10.0
VALOR = {'O': 3.0, 'C': 1.0, 'V': -5.0}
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


if __name__ == "__main__":
    pasos, anterior = bfs()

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
    params = {'nivel': 2, 'umbral_puntos': UMBRAL_PUNTOS, 'limite_pasos': LIMITE_PASOS}
    total, terminated, truncated, puntos_env, victoria = jugar_ruta(ruta, params)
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
        'cota_sin_meta': cota_sin_meta,
    }
    with open(os.path.join('results', 'optimo_exacto.json'), 'w', encoding='utf-8') as f:
        json.dump(resultados, f, indent=4, ensure_ascii=False)
    print('Guardado en', os.path.join('results', 'optimo_exacto.json'))
