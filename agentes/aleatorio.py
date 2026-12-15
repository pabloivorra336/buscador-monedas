"""
    Agente de referencia (baseline): acciones al azar.
    Misma interfaz que QLearning (test devuelve la lista de recompensas),
    pero no aprende: no tiene tabla Q ni train.
"""
import numpy as np
import random


class Aleatorio():
    """
    Agente aleatorio: en cada paso elige una de las 4 acciones al azar.
    """
    def __init__(self, environment, params={}):
        self.env = environment
        self.action_size = self.env.action_space.n

    def test(self, total_episodes):
        results_test = []
        for episode in range(total_episodes):
            state, info = self.env.reset()
            total_reward = 0
            while True:
                # Acción al azar (como la exploración de la ε-greedy)
                action = self.env.action_space.sample()
                next_state, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                if terminated or truncated:
                    break
            results_test.append(total_reward)
        return results_test


if __name__ == "__main__":
    # prueba: 100 partidas en nivel 1 y nivel 2 (uso: python -m agentes.aleatorio)
    from entorno.buscador_env import make_env
    seed = 0
    for params_entorno in [{'nivel': 1}, {'nivel': 2, 'limite_pasos': 50, 'umbral_puntos': 5}]:
        random.seed(seed)
        np.random.seed(seed)
        environment = make_env(params=params_entorno)
        environment.action_space.seed(seed)
        environment.reset(seed=seed)
        agente = Aleatorio(environment=environment)
        results = agente.test(total_episodes=100)
        print('Aleatorio', params_entorno, '| Recompensa media:', np.mean(results), '+-', np.std(results))
        environment.close()
