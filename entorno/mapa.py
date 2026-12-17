"""
Mapa del juego, valores de las monedas y su traducción al formato maze de Four Room.
"""
import numpy as np

# Mapa del juego (18 filas x 6 columnas).
# Leyenda: . suelo, L lava, I inicio, M meta, O oro (+3), C cobre (+1), V envenenada (-5).
# Zonas: filas 0-5 difícil, 6-11 media, 12-17 fácil.
MAPA = [
    "LLM..L",   #  0  zona difícil
    "O.L..L",   #  1
    "L.LV.L",   #  2
    "L....L",   #  3
    "LLL.LL",   #  4
    "C...LL",   #  5
    "LL.L.O",   #  6  zona media
    "...L.L",   #  7
    ".L.L.L",   #  8
    ".L...L",   #  9
    ".LLL.L",   # 10
    ".C.LV.",   # 11
    ".L.L..",   # 12  zona fácil
    ".L...L",   # 13
    "LLL.LL",   # 14
    "O....C",   # 15
    "LL.L.L",   # 16
    "...I..",   # 17
]

# Traducción de cada letra a la de Four Room:
# X pared, _ inicio, G meta, 1/2/3 objetos, espacio suelo.
# Four Room solo admite 3 tipos de objeto: oro = 1, cobre = 2, envenenada = 3.
LETRA_FOUR_ROOM = {'.': ' ', 'L': 'X', 'I': '_', 'M': 'G', 'O': '1', 'C': '2', 'V': '3'}

# Valor de cada tipo de objeto, en el orden del vector de recompensa de Four Room:
# posición 0 = objeto 1 (oro), 1 = objeto 2 (cobre), 2 = objeto 3 (envenenada).
VALORES_MONEDAS = np.array([3.0, 1.0, -5.0])


def mapa_a_maze(mapa=MAPA):
    """
    Convierte el mapa de letras en el array de caracteres que pide Four Room (parámetro maze).
    """
    return np.array([[LETRA_FOUR_ROOM[letra] for letra in fila] for fila in mapa])
