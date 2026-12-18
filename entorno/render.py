import pygame

# Dibujo propio del mapa entero (el render de Four Room solo muestra 13 filas).
# No guarda estado: la posición y las monedas se leen de Four Room en cada llamada.

TAM_CASILLA = 35  # píxeles por casilla

SUELO = (235, 225, 200)
LAVA = (220, 70, 20)
INICIO = (150, 200, 255)
META = (80, 200, 80)
REJILLA = (180, 170, 150)
NEGRO = (0, 0, 0)
AGENTE = (60, 60, 60)
# color de cada moneda según su número en Four Room: 1 oro, 2 cobre, 3 envenenada
COLOR_MONEDA = {'1': (255, 200, 0), '2': (190, 100, 40), '3': (140, 40, 160)}


def dibujar(environment, fps=4):
    """
    Dibuja el mapa, las monedas que quedan y el agente en una ventana de pygame.
    """
    four_room = environment.unwrapped
    filas, columnas = four_room.maze.shape

    # si la ventana no existe, se crea con el tamaño del mapa
    ventana = pygame.display.get_surface()
    if ventana is None:
        pygame.init()
        ventana = pygame.display.set_mode((columnas * TAM_CASILLA, filas * TAM_CASILLA))
        pygame.display.set_caption('El buscador de monedas')

    (fila_agente, col_agente), cogidas = four_room.state
    ventana.fill(SUELO)
    for fila in range(filas):
        for col in range(columnas):
            letra = four_room.maze[fila, col]
            casilla = pygame.Rect(col * TAM_CASILLA, fila * TAM_CASILLA, TAM_CASILLA, TAM_CASILLA)
            if letra == 'X':
                pygame.draw.rect(ventana, LAVA, casilla)
            elif letra == '_':
                pygame.draw.rect(ventana, INICIO, casilla)
            elif letra == 'G':
                pygame.draw.rect(ventana, META, casilla)
            elif letra in COLOR_MONEDA and cogidas[four_room.shape_ids[(fila, col)]] == 0:
                # solo se dibujan las monedas que no se han cogido
                pygame.draw.circle(ventana, COLOR_MONEDA[letra], casilla.center, TAM_CASILLA // 3)
            pygame.draw.rect(ventana, REJILLA, casilla, 1)

    # agente
    centro = (col_agente * TAM_CASILLA + TAM_CASILLA // 2, fila_agente * TAM_CASILLA + TAM_CASILLA // 2)
    pygame.draw.circle(ventana, AGENTE, centro, TAM_CASILLA // 4)
    # paredes exteriores del mapa
    pygame.draw.rect(ventana, NEGRO, ventana.get_rect(), 3)

    pygame.event.pump()
    pygame.display.update()
    pygame.time.delay(int(1000 / fps))


def cerrar():
    """
    Cierra la ventana si está abierta.
    """
    if pygame.display.get_surface() is not None:
        pygame.quit()


if __name__ == "__main__":
    # prueba: la ruta hecha a mano de test_ruta_a_mano, dibujada
    from entorno.buscador_env import test_ruta_a_mano
    test_ruta_a_mano(render_mode='human')
