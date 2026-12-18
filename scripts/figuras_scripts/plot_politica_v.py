"""
    Mapa de la política voraz y de V(s) = max_a Q(s, a) sobre el mapa, para los tres métodos
    (experimento final: nivel 2, semilla 10). La política se dibuja con las banderas iniciales
    (ninguna moneda cogida); V(s) es, en cada casilla, el máximo de max_a Q(s, a) entre todas las
    combinaciones de banderas visitadas. Solo lee los modelos; guarda figuras/politica_v.png.
"""
from entorno.buscador_env import make_env
from entorno.mapa import MAPA
from scripts.entrenar_scripts.buscador_train import read_config, AGENTES
from scripts.figuras_scripts.plot_policy import jugar_partida_voraz
from scripts.figuras_scripts.plot_rutas_final import dibujar_mapa, VALOR
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import random
import os

# tablas Q del experimento final (nivel 2, semilla 10)
NOMBRES = ['qlearning', 'sarsa', 'expected_sarsa']
SEMILLA = 10
CONFIG = os.path.join('configs', 'final.yaml')

# acción -> (dx, dy) de la flecha en coordenadas de la figura (y = fila, hacia abajo)
# (0 izquierda, 1 arriba, 2 derecha, 3 abajo)
FLECHA = {0: (-1, 0), 1: (0, -1), 2: (1, 0), 3: (0, 1)}
LARGO = 0.3          # media longitud de la flecha (en casillas)
GRIS = 'lightgray'   # casilla con el estado no visitado (Q todo cero)


def tabla_politica_v(agente, banderas):
    """
    Para cada casilla libre (no lava), la clave del estado con esas banderas.
    Devuelve dos diccionarios (fila, columna) -> mejor acción y (fila, columna) -> V(s);
    las casillas cuyo estado no se visitó (no está en la tabla o Q todo cero) no aparecen.
    """
    politica = {}
    valores = {}
    for fila in range(len(MAPA)):
        for col in range(len(MAPA[0])):
            if MAPA[fila][col] == 'L':
                continue
            state = np.array([fila, col] + list(banderas))
            clave = agente.clave_estado(state)
            # se mira la tabla sin crear entradas nuevas en el defaultdict
            if clave not in agente.q_table or np.all(agente.q_table[clave] == 0):
                continue
            q = agente.q_table[clave]
            politica[(fila, col)] = int(np.argmax(q))
            valores[(fila, col)] = float(np.max(q))
    return politica, valores


def tabla_v_max(agente):
    """
    Para cada casilla, el mejor valor conocido: el máximo de max_a Q(s, a) entre todos los
    estados visitados en esa casilla (cualquier combinación de banderas de monedas).
    Devuelve un diccionario (fila, columna) -> V; las casillas nunca visitadas no aparecen.
    """
    valores = {}
    for clave, q in agente.q_table.items():
        if np.all(q == 0):
            continue
        casilla = (clave[0], clave[1])
        v = float(np.max(q))
        if casilla not in valores or v > valores[casilla]:
            valores[casilla] = v
    return valores


def casillas_no_visitadas(ax, visitadas):
    """
    Pinta en gris las casillas libres cuyo estado no se visitó.
    zorder 1: quedan debajo de las letras de dibujar_mapa.
    """
    for fila in range(len(MAPA)):
        for col in range(len(MAPA[0])):
            if MAPA[fila][col] != 'L' and (fila, col) not in visitadas:
                ax.add_patch(Rectangle((col, fila), 1, 1, facecolor=GRIS, edgecolor='gray',
                                       linewidth=0.5, zorder=1))


def plot_politica_v():
    config = read_config(CONFIG)
    datos = {}
    for agente_nombre in NOMBRES:
        random.seed(SEMILLA)
        np.random.seed(SEMILLA)
        environment = make_env(params=config['entorno'])
        agente = AGENTES[agente_nombre](environment=environment, params=config['agentes'][agente_nombre]['params'])
        agente.read_model(filename=os.path.join('models', 'qtable_' + agente_nombre + '_nivel2_semilla' +
                                                str(SEMILLA) + '.pkl'))
        # banderas iniciales tomadas del entorno (orden de Four Room: por (columna, fila))
        state, info = environment.reset(seed=SEMILLA)
        inicio = (int(state[0]), int(state[1]))
        banderas = [int(x) for x in state[2:]]
        politica, _ = tabla_politica_v(agente, banderas)
        valores = tabla_v_max(agente)
        # comprobación: la flecha de la salida = primer paso de la partida voraz
        posiciones, acciones, total_reward, puntos, terminated = jugar_partida_voraz(agente, environment, SEMILLA)
        environment.close()
        print(agente_nombre, '| banderas:', banderas, '| casillas con política:', len(politica), '| casillas con V(s):', len(valores),
              '| acción en la salida:', politica.get(inicio), '| primer paso voraz:', acciones[0],
              '| coinciden:', politica.get(inicio) == acciones[0])
        datos[agente_nombre] = (politica, valores)

    # misma escala de color de V(s) en los tres métodos
    todos = [v for _, valores in datos.values() for v in valores.values()]
    norm = plt.Normalize(vmin=min(todos), vmax=max(todos))
    # escala secuencial de claro a oscuro (azul), distinta del negro de la lava
    cmap = plt.get_cmap('YlGnBu')

    # una subfigura por fila, cada una con su título
    fig = plt.figure(figsize=(10, 13), layout='constrained')
    sub_politica, sub_v = fig.subfigures(2, 1)
    axes_politica = sub_politica.subplots(1, 3)
    axes_v = sub_v.subplots(1, 3)
    for j, agente_nombre in enumerate(NOMBRES):
        politica, valores = datos[agente_nombre]
        # fila 1: política voraz (banderas a cero)
        ax = axes_politica[j]
        dibujar_mapa(ax)
        casillas_no_visitadas(ax, politica)
        for (fila, col), action in politica.items():
            dx, dy = FLECHA[action]
            x, y = col + 0.5, fila + 0.5
            ax.annotate('', xy=(x + dx * LARGO, y + dy * LARGO), xytext=(x - dx * LARGO, y - dy * LARGO),
                        arrowprops=dict(arrowstyle='->', color='black', linewidth=1.5))
        ax.set_title(agente_nombre, fontsize=10)
        # fila 2: V(s), máximo entre todas las combinaciones de banderas
        ax = axes_v[j]
        dibujar_mapa(ax)
        casillas_no_visitadas(ax, valores)
        for (fila, col), v in valores.items():
            ax.add_patch(Rectangle((col, fila), 1, 1, facecolor=cmap(norm(v)), edgecolor='gray',
                                   linewidth=0.5, zorder=1))
        ax.set_title(agente_nombre, fontsize=10)
    sub_politica.suptitle('Política voraz con las banderas a cero (ninguna moneda cogida)\n'
                          'nivel 2, semilla ' + str(SEMILLA))
    sub_v.suptitle('V(s): mejor valor conocido en cada casilla (cualquier combinación de monedas)')

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sub_v.colorbar(sm, ax=axes_v, shrink=0.8, label='V(s) = máx. de max_a Q(s, a) (recompensa esperada)')

    leyenda = [Patch(facecolor='black', label='Lava (pared)'),
               Patch(facecolor=GRIS, edgecolor='gray', label='Estado no visitado (Q = 0)'),
               Line2D([], [], linestyle='none', label='I salida · M meta'),
               Line2D([], [], linestyle='none', label='O oro (%+g) · C cobre (%+g) · V envenenada (%+g)'
                      % (VALOR['O'], VALOR['C'], VALOR['V']))]
    sub_v.legend(handles=leyenda, loc='outside lower center', ncol=2, fontsize=8)

    os.makedirs('figuras', exist_ok=True)
    filename = os.path.join('figuras', 'politica_v.png')
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print('Figura guardada en', filename)


if __name__ == "__main__":
    # uso: python -m scripts.figuras_scripts.plot_politica_v
    plot_politica_v()
