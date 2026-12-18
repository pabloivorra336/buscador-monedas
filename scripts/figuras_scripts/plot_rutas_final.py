from entorno.buscador_env import make_env
from entorno.mapa import MAPA, LETRA_FOUR_ROOM, VALORES_MONEDAS
from scripts.entrenar_scripts.buscador_train import read_config, AGENTES
from scripts.figuras_scripts.plot_policy import jugar_partida_voraz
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

# casillas de moneda: letra del mapa -> valor (VALORES_MONEDAS va en el orden oro, cobre, envenenada,
# que son los objetos 1, 2 y 3 de Four Room)
VALOR = {letra: VALORES_MONEDAS[int(LETRA_FOUR_ROOM[letra]) - 1] for letra in ['O', 'C', 'V']}

# desplazamiento perpendicular a la flecha, por cada vez que se repite una casilla
SEPARACION = 0.15


def dibujar_mapa(ax):
    """
    Dibuja el mapa: lava en negro y letra en cada casilla especial (I, M, O, C, V).
    """
    filas, columnas = len(MAPA), len(MAPA[0])
    for fila in range(filas):
        for col in range(columnas):
            letra = MAPA[fila][col]
            fondo = 'black' if letra == 'L' else 'white'
            ax.add_patch(Rectangle((col, fila), 1, 1, facecolor=fondo, edgecolor='gray', linewidth=0.5))
            if letra in ['I', 'M', 'O', 'C', 'V']:
                ax.text(col + 0.05, fila + 0.05, letra, fontsize=7, fontweight='bold', ha='left', va='top',
                        bbox=dict(boxstyle='round,pad=0.1', facecolor='white', edgecolor='black'))
    ax.set_xlim(0, columnas)
    ax.set_ylim(filas, 0)   # fila 0 arriba
    ax.set_aspect('equal')
    ax.set_xticks(np.arange(columnas) + 0.5, labels=range(columnas))
    ax.set_yticks(np.arange(filas) + 0.5, labels=range(filas))
    ax.set_xlabel('Columna del mapa')
    ax.set_ylabel('Fila del mapa')


def dibujar_ruta(ax, posiciones, cmap, norm):
    """
    Dibuja la ruta con una flecha por paso, coloreada según el número del paso.
    Si la casilla de salida ya se usó antes, la flecha se desplaza un poco (perpendicular).
    Si el agente choca con una pared y no se mueve, se marca con una x.
    """
    veces = {}   # veces que se ha salido de cada casilla
    for paso in range(len(posiciones) - 1):
        (f0, c0), (f1, c1) = posiciones[paso], posiciones[paso + 1]
        k = veces.get((f0, c0), 0)
        veces[(f0, c0)] = k + 1
        color = cmap(norm(paso + 1))
        if (f0, c0) == (f1, c1):
            ax.plot(c0 + 0.5, f0 + 0.5, 'x', color=color, markersize=8, markeredgewidth=2)
            continue
        # vector perpendicular al movimiento: (dy, dx) girado
        px, py = -(f1 - f0), (c1 - c0)
        d = SEPARACION * k
        ax.annotate('', xy=(c1 + 0.5 + px * d, f1 + 0.5 + py * d),
                    xytext=(c0 + 0.5 + px * d, f0 + 0.5 + py * d),
                    arrowprops=dict(arrowstyle='->', color=color, linewidth=2, shrinkA=2, shrinkB=2))


def monedas_cogidas(posiciones):
    """
    Casillas de moneda (O, C, V) por las que pasa la ruta: al pisarlas se cogen.
    """
    cogidas = []
    for fila, col in posiciones:
        if MAPA[fila][col] in VALOR and (fila, col) not in cogidas:
            cogidas.append((fila, col))
    return cogidas


def plot_rutas_final():
    config = read_config(CONFIG)
    partidas = {}
    for agente_nombre in NOMBRES:
        random.seed(SEMILLA)
        np.random.seed(SEMILLA)
        environment = make_env(params=config['entorno'])
        agente = AGENTES[agente_nombre](environment=environment, params=config['agentes'][agente_nombre]['params'])
        agente.read_model(filename=os.path.join('models', 'qtable_' + agente_nombre + '_nivel2_semilla' +
                                                str(SEMILLA) + '.pkl'))
        posiciones, acciones, total_reward, puntos, terminated = jugar_partida_voraz(agente, environment, SEMILLA)
        environment.close()
        partidas[agente_nombre] = (posiciones, acciones, total_reward, puntos, terminated)
        final = 'llega a la meta' if terminated else 'no llega a la meta'
        print(agente_nombre, '| Pasos:', len(acciones), '| Recompensa total:', total_reward,
              '| Puntos:', puntos, '|', final)

    # misma escala de color (número de paso) en los tres paneles
    max_pasos = max(len(p[1]) for p in partidas.values())
    norm = plt.Normalize(vmin=1, vmax=max_pasos)
    cmap = plt.get_cmap('viridis')

    fig, axes = plt.subplots(1, 3, figsize=(10, 8.5))
    for ax, agente_nombre in zip(axes, NOMBRES):
        posiciones, acciones, total_reward, puntos, terminated = partidas[agente_nombre]
        dibujar_mapa(ax)
        dibujar_ruta(ax, posiciones, cmap, norm)
        for fila, col in monedas_cogidas(posiciones):
            # círculo rojo alrededor de la moneda cogida
            ax.plot(col + 0.5, fila + 0.5, 'o', markersize=16, markerfacecolor='none',
                    markeredgecolor='red', markeredgewidth=2)
        ax.set_title(agente_nombre + '\nrecompensa ' + str(total_reward) + '\n' + str(len(acciones)) +
                     ' pasos, puntos ' + str(puntos), fontsize=10)
    fig.suptitle('Partida voraz (ε = 0) de cada método, nivel 2, semilla ' + str(SEMILLA))

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=axes, shrink=0.6, label='Paso')

    leyenda = [Patch(facecolor='black', label='Lava'),
               Line2D([], [], marker='o', linestyle='none', markersize=10, markerfacecolor='none',
                      markeredgecolor='red', markeredgewidth=2, label='Moneda cogida'),
               Line2D([], [], marker='x', linestyle='none', color='gray', label='Choque (no se mueve)'),
               Line2D([], [], linestyle='none', label='I salida · M meta'),
               Line2D([], [], linestyle='none', label='O oro (%+g) · C cobre (%+g) · V envenenada (%+g)'
                      % (VALOR['O'], VALOR['C'], VALOR['V']))]
    fig.legend(handles=leyenda, loc='lower center', ncol=3, fontsize=8)

    os.makedirs('figuras', exist_ok=True)
    filename = os.path.join('figuras', 'rutas_final.png')
    fig.savefig(filename, dpi=150)
    print('Figura guardada en', filename)


if __name__ == "__main__":
    plot_rutas_final()
