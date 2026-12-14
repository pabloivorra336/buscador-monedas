import random
import numpy as np
import gymnasium as gym
import mo_gymnasium as mo_gym
from entorno.mapa import MAPA, VALORES_MONEDAS, mapa_a_maze


class BuscadorWrapper(gym.Wrapper):
    """
    Wrapper sobre Four Room que solo cambia las recompensas.
    Nivel 1: monedas fijas. Recompensa escalar:
        - oro +3, cobre +1, envenenada -5 (cada moneda una sola vez)
        - llegar a la meta: recompensa_meta (+10) y acaba la partida
    """
    def __init__(self, environment, params={}, render_mode=None):
        super().__init__(environment)
        self.nivel = params.get('nivel', 1)
        self.recompensa_meta = params.get('recompensa_meta', 10.0)
        # puntos = suma de las monedas cogidas (el +10 de la meta no cuenta)
        self.puntos = 0.0
        # dibujo propio (entorno/render.py); Four Room se crea sin render
        self.modo_render = render_mode

    def render(self):
        # se importa aquí para que el entrenamiento no cargue render.py
        from entorno.render import dibujar
        dibujar(self.env)

    def close(self):
        if self.modo_render == 'human':
            from entorno.render import cerrar
            cerrar()
        super().close()

    def reset(self, **kwargs):
        self.puntos = 0.0
        obs, info = self.env.reset(**kwargs)
        info['puntos'] = self.puntos
        if self.modo_render == 'human':
            self.render()
        return obs, info

    def step(self, action):
        obs, reward_vec, terminated, truncated, info = self.env.step(action)
        if terminated:
            # Four Room da [1, 1, 1] en la meta: se sustituye por la recompensa de meta
            reward = self.recompensa_meta
        else:
            # vector (oro, cobre, envenenada) -> valor en puntos de la moneda cogida
            reward = float(np.dot(VALORES_MONEDAS, reward_vec))
            self.puntos += reward
        info['puntos'] = self.puntos
        if self.modo_render == 'human':
            self.render()
        return obs, reward, terminated, truncated, info


def make_env(params={}, render_mode=None):
    """
    Crea Four Room con nuestro mapa y le pone el wrapper.
    Four Room va sin render (su ventana solo muestra 13 filas); dibuja el wrapper.
    """
    maze = mapa_a_maze(MAPA)
    environment = mo_gym.make("four-room-v0", maze=maze)
    return BuscadorWrapper(environment, params=params, render_mode=render_mode)


def test_ruta_a_mano(render_mode=None):
    """
    Comprobación de cordura: ruta escrita a mano con la recompensa esperada en cada paso.
    Acciones: 0 izquierda, 1 arriba, 2 derecha, 3 abajo.
    """
    # (acción, recompensa esperada)
    ruta = [(1, 0)]                                   # (17,3) choca con lava: no se mueve
    ruta += [(0, 0), (1, 0), (1, 0), (0, 0)]          # -> (15,1)
    ruta += [(0, 3)]                                  # (15,0) oro +3
    ruta += [(2, 0)] * 3 + [(1, 0)] * 2 + [(0, 0)]    # -> (13,2)
    ruta += [(1, 0)] * 2                              # -> (11,2)
    ruta += [(0, 1)]                                  # (11,1) cobre +1
    ruta += [(0, 0)] + [(1, 0)] * 4                   # -> (7,0)
    ruta += [(2, 0)] * 2 + [(1, 0)] * 2 + [(0, 0)]    # -> (5,1)
    ruta += [(0, 1)]                                  # (5,0) cobre +1
    ruta += [(2, 0)] * 3 + [(1, 0)] * 2               # -> (3,3)
    ruta += [(0, 0)] * 2 + [(1, 0)] * 2               # -> (1,1)
    ruta += [(0, 3)]                                  # (1,0) oro +3
    ruta += [(2, 0), (0, 0), (2, 0)]                  # vuelve a (1,0): ya cogida, 0
    ruta += [(3, 0)] * 2 + [(2, 0)] * 2               # -> (3,3)
    ruta += [(1, -5)]                                 # (2,3) envenenada -5
    ruta += [(1, 0), (1, 0)]                          # -> (0,3)
    ruta += [(0, 10)]                                 # (0,2) meta +10

    environment = make_env(params={'nivel': 1}, render_mode=render_mode)
    state, info = environment.reset(seed=0)
    total_reward = 0
    for i, (action, reward_esperada) in enumerate(ruta):
        state, reward, terminated, truncated, info = environment.step(action)
        total_reward += reward
        assert reward == reward_esperada, f'Paso {i}: recompensa {reward}, esperada {reward_esperada}'
        # solo el último paso (la meta) acaba la partida
        assert terminated == (i == len(ruta) - 1), f'Paso {i}: terminated={terminated}'
    print('Ruta a mano OK')
    print('Pasos:', len(ruta), '| Recompensa total:', total_reward, '| Puntos:', info['puntos'],
          '| Estado final:', state)
    environment.close()


def test_aleatorio(total_episodes=1000, seed=0):
    """
    Agente aleatorio: juega partidas con acciones al azar.
    """
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params={'nivel': 1})
    environment.action_space.seed(seed)
    rewards = []
    steps = []
    victorias = 0
    for episode in range(total_episodes):
        state, info = environment.reset(seed=seed + episode)
        done = False
        total_reward = 0
        n_steps = 0
        while not done:
            action = environment.action_space.sample()
            state, reward, terminated, truncated, info = environment.step(action)
            done = terminated or truncated
            total_reward += reward
            n_steps += 1
        rewards.append(total_reward)
        steps.append(n_steps)
        if terminated:
            victorias += 1
    print('Agente aleatorio,', total_episodes, 'partidas')
    print('Recompensa media:', np.mean(rewards), '+-', np.std(rewards))
    print('Pasos medios:', np.mean(steps))
    print('% llega a la meta:', 100 * victorias / total_episodes)
    environment.close()


if __name__ == "__main__":
    test_ruta_a_mano()
    test_aleatorio()
