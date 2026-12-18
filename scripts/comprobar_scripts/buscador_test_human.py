from entorno.buscador_env import make_env
from scripts.entrenar_scripts.buscador_train import read_config
import pygame
import time
import os
import sys


def test_human(config_file):
    # Mismo entorno y wrapper que el agente; render propio (entorno/render.py)
    config = read_config(config_file)
    environment = make_env(params=config['entorno'], render_mode='human')
    # Inicializar pygame para leer el teclado
    pygame.init()
    # Acciones de Four Room:
    # 0: izquierda | 1: arriba | 2: derecha | 3: abajo
    teclas = {pygame.K_LEFT: 0, pygame.K_UP: 1, pygame.K_RIGHT: 2, pygame.K_DOWN: 3}
    state, info = environment.reset(seed=config['semilla'])
    total_reward = 0
    n_steps = 0
    running = True

    # reglas de la partida (las mismas que ve el agente)
    limite_pasos = environment.spec.max_episode_steps
    if environment.nivel >= 2:
        umbral = f"{environment.umbral_puntos} puntos"
    else:
        umbral = "sin umbral"
    print(f"Nivel {environment.nivel} | Umbral: {umbral} | Límite: {limite_pasos} pasos"
          f" | Penalización por paso: {environment.penalizacion_paso}")
    print("Controles. FLECHAS: mover una casilla | [R] reiniciar | [Esc] salir")
    while running:
        for event in pygame.event.get():
            # cerrar la ventana o Esc: salir
            if event.type == pygame.QUIT:
                running = False
            # KEYDOWN: un movimiento por pulsación (mantener la tecla no repite)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    print("Partida reiniciada")
                    state, info = environment.reset()
                    total_reward = 0
                    n_steps = 0
                elif event.key in teclas:
                    action = teclas[event.key]
                    next_state, reward, terminated, truncated, info = environment.step(action)
                    total_reward += reward
                    n_steps += 1
                    print(f"Paso {n_steps}/{limite_pasos}: recompensa {reward:+.2f}"
                          f" | puntos {info['puntos']:.0f}")
                    if terminated or truncated:
                        if info['lava']:
                            print("Fin: pisa lava.")
                        elif terminated and environment.nivel >= 2:
                            if info['puntos'] >= environment.umbral_puntos:
                                print("Fin: llega a la meta con el umbral. ¡Victoria!")
                            else:
                                print("Fin: llega a la meta sin el umbral.")
                        elif terminated:
                            print("Fin: llega a la meta.")
                        else:
                            print("Fin: límite de pasos.")
                        print(f"Recompensa total: {total_reward:.2f} | Puntos: {info['puntos']:.0f}"
                              f" | Pasos: {n_steps}")
                        time.sleep(1)  # pausa breve antes de reiniciar
                        state, info = environment.reset()
                        total_reward = 0
                        n_steps = 0
    environment.close()
    pygame.quit()


if __name__ == "__main__":
    # uso: python -m scripts.comprobar_scripts.buscador_test_human [configs/base.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'base.yaml')
    test_human(config_file)
