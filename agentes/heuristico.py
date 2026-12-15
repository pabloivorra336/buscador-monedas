"""
    Agente de referencia (baseline): camino más corto a la meta, sin desviarse.
    Misma interfaz que QLearning (test devuelve la lista de recompensas),
    pero no aprende: no tiene tabla Q ni train.
"""
import numpy as np
import random
from collections import deque
from entorno.mapa import MAPA

# Movimiento de cada acción de Four Room: 0 izquierda, 1 arriba, 2 derecha, 3 abajo
MOVIMIENTOS = [(0, -1), (-1, 0), (0, 1), (1, 0)]


class Heuristico():
    """
    Agente heurístico: va a la meta por el camino más corto e ignora las monedas.
    La lava es pared (lava_mortal=False). Las envenenadas se pisan si están en el camino.
    """
    def __init__(self, environment, params={}):
        self.env = environment
        self.action_size = self.env.action_space.n
        self.mapa = params.get('mapa', MAPA)
        self.distancias = self.calcular_distancias()

    def calcular_distancias(self):
        """
        Búsqueda en anchura (BFS) desde la meta: nº de pasos de cada casilla a la meta.
        """
        filas, columnas = len(self.mapa), len(self.mapa[0])
        meta = [(f, c) for f in range(filas) for c in range(columnas) if self.mapa[f][c] == 'M'][0]
        distancias = {meta: 0}
        cola = deque([meta])
        while cola:
            f, c = cola.popleft()
            for df, dc in MOVIMIENTOS:
                vecina = (f + df, c + dc)
                if 0 <= vecina[0] < filas and 0 <= vecina[1] < columnas \
                        and self.mapa[vecina[0]][vecina[1]] != 'L' and vecina not in distancias:
                    distancias[vecina] = distancias[(f, c)] + 1
                    cola.append(vecina)
        return distancias

    def elegir_accion(self, state):
        """
        Primera acción (en el orden 0, 1, 2, 3) que lleva a una casilla un paso más cerca de la meta.
        """
        f, c = int(state[0]), int(state[1])
        for action, (df, dc) in enumerate(MOVIMIENTOS):
            if self.distancias.get((f + df, c + dc), np.inf) == self.distancias[(f, c)] - 1:
                return action

    def test(self, total_episodes):
        results_test = []
        for episode in range(total_episodes):
            state, info = self.env.reset()
            total_reward = 0
            while True:
                action = self.elegir_accion(state)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                if terminated or truncated:
                    break
                state = next_state
            results_test.append(total_reward)
        return results_test


if __name__ == "__main__":
    # prueba: 100 partidas en nivel 1 y nivel 2 (uso: python -m agentes.heuristico)
    from entorno.buscador_env import make_env
    seed = 0
    for params_entorno in [{'nivel': 1}, {'nivel': 2, 'limite_pasos': 50, 'umbral_puntos': 5}]:
        random.seed(seed)
        np.random.seed(seed)
        environment = make_env(params=params_entorno)
        environment.reset(seed=seed)
        agente = Heuristico(environment=environment)
        print('Pasos de la salida a la meta:', agente.distancias[(17, 3)])
        results = agente.test(total_episodes=100)
        print('Heurístico', params_entorno, '| Recompensa media:', np.mean(results), '+-', np.std(results))
        environment.close()
