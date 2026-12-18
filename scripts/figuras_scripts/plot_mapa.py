from entorno.mapa import MAPA, LETRA_FOUR_ROOM, VALORES_MONEDAS
from matplotlib.patches import Rectangle, Circle, Patch
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import os

# archivo de salida
SALIDA = os.path.join('figuras', 'mapa_juego.png')

# colores sobrios (apagados)
COLOR_LAVA = '#2f3b4c'      # azul marino grisáceo
COLOR_SUELO = '#f2f0eb'     # gris muy claro
COLOR_BORDE = '#c8c4bb'     # líneas de la rejilla
COLOR_MONEDA = {'O': '#c9a227',   # dorado
                'C': '#b06a3b',   # cobrizo
                'V': '#7a4a6e'}   # morado apagado
NOMBRE_MONEDA = {'O': 'Oro', 'C': 'Cobre', 'V': 'Envenenada'}

# valor de cada moneda leído de mapa.py (VALORES_MONEDAS va en el orden de los objetos 1, 2 y 3 de Four Room)
VALOR = {letra: VALORES_MONEDAS[int(LETRA_FOUR_ROOM[letra]) - 1] for letra in ['O', 'C', 'V']}


def texto_valor(valor):
    """
    Valor de la moneda con signo: +3, +1, −5.
    """
    return f'{valor:+.0f}'.replace('-', '−')


def dibujar_mapa(ax):
    """
    Dibuja el mapa: lava, suelo, inicio (I), meta (M) y monedas (círculo con su valor).
    """
    filas, columnas = len(MAPA), len(MAPA[0])
    for fila in range(filas):
        for col in range(columnas):
            letra = MAPA[fila][col]
            fondo = COLOR_LAVA if letra == 'L' else COLOR_SUELO
            ax.add_patch(Rectangle((col, fila), 1, 1, facecolor=fondo, edgecolor=COLOR_BORDE, linewidth=0.6))
            if letra in ['I', 'M']:
                ax.text(col + 0.5, fila + 0.5, letra, fontsize=13, fontweight='bold', color='#333333',
                        ha='center', va='center')
            elif letra in COLOR_MONEDA:
                ax.add_patch(Circle((col + 0.5, fila + 0.5), 0.36, facecolor=COLOR_MONEDA[letra],
                                    edgecolor='#3a3a3a', linewidth=0.6))
                ax.text(col + 0.5, fila + 0.5, texto_valor(VALOR[letra]), fontsize=8.5, fontweight='bold',
                        color='white', ha='center', va='center')
    ax.set_xlim(0, columnas)
    ax.set_ylim(filas, 0)   # fila 0 arriba
    ax.set_aspect('equal')
    ax.set_xticks(np.arange(columnas) + 0.5, labels=range(columnas))
    ax.set_yticks(np.arange(filas) + 0.5, labels=range(filas))
    ax.tick_params(length=0, labelsize=8)
    ax.set_xlabel('Columna', fontsize=9)
    ax.set_ylabel('Fila', fontsize=9)
    for borde in ax.spines.values():
        borde.set_visible(False)


def leyenda(fig):
    """
    Leyenda debajo del mapa.
    """
    elementos = [Patch(facecolor=COLOR_LAVA, edgecolor=COLOR_BORDE, label='Lava'),
                 Patch(facecolor=COLOR_SUELO, edgecolor=COLOR_BORDE, label='Suelo'),
                 Line2D([], [], marker=r'$\mathbf{I}$', color='#333333', linestyle='', markersize=7, label='Inicio'),
                 Line2D([], [], marker=r'$\mathbf{M}$', color='#333333', linestyle='', markersize=9, label='Meta')]
    for letra in ['O', 'C', 'V']:
        elementos.append(Line2D([], [], marker='o', linestyle='', markersize=9, markerfacecolor=COLOR_MONEDA[letra],
                                markeredgecolor='#3a3a3a',
                                label=f'{NOMBRE_MONEDA[letra]} ({texto_valor(VALOR[letra])})'))
    fig.legend(handles=elementos, loc='lower center', ncol=2, fontsize=8, frameon=False,
               columnspacing=1.2, handletextpad=0.5)


if __name__ == '__main__':
    fig, ax = plt.subplots(figsize=(4, 7))
    dibujar_mapa(ax)
    leyenda(fig)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.98, bottom=0.17)
    fig.savefig(SALIDA, dpi=200)
    print(f'Figura guardada en {SALIDA}')
