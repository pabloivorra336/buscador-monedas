"""
    Dibuja sobre el mapa la ruta voraz (ε = 0) que sigue un agente entrenado en
    una partida (niveles 1 y 2). No es un mapa de política: solo muestra las
    casillas por las que pasa y la acción de cada paso, no la mejor acción de
    todas las casillas. Guarda la figura en figuras/ruta_<agente>_nivel<n>.png.
"""
from entorno.buscador_env import make_env
from entorno.mapa import MAPA, LETRA_FOUR_ROOM
from entorno.render import SUELO, LAVA, INICIO, META, REJILLA, NEGRO, COLOR_MONEDA
from scripts.entrenar_scripts.buscador_train import read_config, model_filename, AGENTES
from matplotlib.patches import Rectangle, Circle
import matplotlib.pyplot as plt
import numpy as np
import random
import os
import sys

# configuración del entorno de cada nivel (la misma que se usó para entrenar)
CONFIG_NIVEL = {1: os.path.join('configs', 'base.yaml'),
                2: os.path.join('configs', 'nivel2.yaml')}

# desplazamiento del número del paso según la acción, para que no se tape con la flecha
# (0 izquierda, 1 arriba, 2 derecha, 3 abajo) -> (dx, dy) en coordenadas de la figura
DESPLAZAMIENTO = {0: (0, -0.18), 1: (0.18, 0), 2: (0, 0.18), 3: (-0.18, 0)}


def color(rgb):
    """
    Pasa un color de pygame (0-255) a matplotlib (0-1).
    """
    return tuple(c / 255 for c in rgb)


def jugar_partida_voraz(agente, environment, seed):
    """
    Juega una partida voraz (ε = 0) y guarda la ruta.
    Devuelve las posiciones (fila, columna), las acciones, la recompensa total, los puntos
    y terminated: True si llegó a la meta; False si se acabó el tiempo sin llegar.
    """
    state, info = environment.reset(seed=seed)
    state_d = agente.clave_estado(state)
    posiciones = [(int(state[0]), int(state[1]))]
    acciones = []
    total_reward = 0
    while True:
        action = int(np.argmax(agente.q_table[state_d]))  # Exploit
        next_state, reward, terminated, truncated, info = environment.step(action)
        total_reward += reward
        acciones.append(action)
        posiciones.append((int(next_state[0]), int(next_state[1])))
        if terminated or truncated:
            break
        state_d = agente.clave_estado(next_state)
    return posiciones, acciones, total_reward, info['puntos'], terminated


def dibujar_mapa(ax):
    """
    Dibuja el mapa entero con los colores de entorno/render.py.
    """
    filas, columnas = len(MAPA), len(MAPA[0])
    for fila in range(filas):
        for col in range(columnas):
            letra = MAPA[fila][col]
            fondo = SUELO
            if letra == 'L':
                fondo = LAVA
            elif letra == 'I':
                fondo = INICIO
            elif letra == 'M':
                fondo = META
            # y = fila: el eje y se invierte después para que la fila 0 quede arriba
            ax.add_patch(Rectangle((col, fila), 1, 1, facecolor=color(fondo),
                                   edgecolor=color(REJILLA), linewidth=0.8))
            numero = LETRA_FOUR_ROOM[letra]
            if numero in COLOR_MONEDA:
                # todas las monedas del mapa al empezar la partida
                ax.add_patch(Circle((col + 0.5, fila + 0.5), 1 / 3, facecolor=color(COLOR_MONEDA[numero])))
    # paredes exteriores del mapa
    ax.add_patch(Rectangle((0, 0), columnas, filas, fill=False, edgecolor=color(NEGRO), linewidth=3))
    ax.set_xlim(0, columnas)
    ax.set_ylim(filas, 0)
    ax.set_aspect('equal')
    ax.set_xticks(np.arange(columnas) + 0.5, labels=range(columnas))
    ax.set_yticks(np.arange(filas) + 0.5, labels=range(filas))
    ax.set_xlabel('Columna')
    ax.set_ylabel('Fila')


def dibujar_ruta(ax, posiciones, acciones):
    """
    Dibuja la ruta con flechas de casilla a casilla y el número de cada paso.
    Si el agente choca con una pared y no se mueve, se marca con una x.
    """
    for paso, action in enumerate(acciones):
        (f0, c0), (f1, c1) = posiciones[paso], posiciones[paso + 1]
        dx, dy = DESPLAZAMIENTO[action]
        x0, y0, x1, y1 = c0 + 0.5, f0 + 0.5, c1 + 0.5, f1 + 0.5
        if (f0, c0) == (f1, c1):
            ax.plot(x0, y0, 'x', color='black', markersize=8)
            xm, ym = x0, y0
        else:
            # la flecha se aparta un poco hacia el lado de su número: en una ida y vuelta
            # por las mismas casillas, las dos flechas no se tapan
            ax.annotate('', xy=(x1 + dx / 3, y1 + dy / 3), xytext=(x0 + dx / 3, y0 + dy / 3),
                        arrowprops=dict(arrowstyle='->', color='black', linewidth=1.5))
            xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(xm + dx, ym + dy, str(paso + 1), fontsize=6, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.1', facecolor='white', edgecolor='none', alpha=0.8))


def plot_policy(agente_nombre, nivel):
    config = read_config(CONFIG_NIVEL[nivel])
    config['agente'] = agente_nombre
    seed = config['semilla']
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params=config['entorno'])
    agente = AGENTES[agente_nombre](environment=environment)
    agente.read_model(filename=model_filename(config))
    posiciones, acciones, total_reward, puntos, terminated = jugar_partida_voraz(agente, environment, seed)
    environment.close()
    final = 'llega a la meta' if terminated else 'no llega a la meta'
    print(agente_nombre, 'nivel', nivel, '| Pasos:', len(acciones), '| Recompensa total:', total_reward,
          '| Puntos:', puntos, '|', final)

    fig, ax = plt.subplots(figsize=(4.5, 11))
    dibujar_mapa(ax)
    dibujar_ruta(ax, posiciones, acciones)
    ax.set_title('Ruta voraz: ' + agente_nombre + ', nivel ' + str(nivel) + '\n' +
                 str(len(acciones)) + ' pasos, recompensa total ' + str(total_reward) +
                 ', puntos ' + str(puntos), fontsize=10)
    fig.tight_layout()
    os.makedirs('figuras', exist_ok=True)
    filename = os.path.join('figuras', 'ruta_' + agente_nombre + '_nivel' + str(nivel) + '.png')
    fig.savefig(filename, dpi=150)
    print('Figura guardada en', filename)


if __name__ == "__main__":
    # uso: python -m scripts.figuras_scripts.plot_policy [agente] [nivel]   (por defecto: qlearning 2)
    agente_nombre = sys.argv[1] if len(sys.argv) > 1 else 'qlearning'
    nivel = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    plot_policy(agente_nombre, nivel)
