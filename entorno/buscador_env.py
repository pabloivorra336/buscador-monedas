"""
Entorno del juego: Four Room de MO-Gymnasium con nuestro mapa (make_env) y un wrapper
(BuscadorWrapper) que cambia recompensas y finales de partida, y dibuja la partida.
También tiene las comprobaciones de cordura (rutas a mano y agente aleatorio).
uso: python -m entorno.buscador_env
"""
import random
import numpy as np
import gymnasium as gym
import mo_gymnasium as mo_gym
from entorno.mapa import MAPA, VALORES_MONEDAS, mapa_a_maze


class BuscadorWrapper(gym.Wrapper):
    """
    Wrapper sobre Four Room que cambia las recompensas. Además dibuja la partida
    (render/close) y añade info['puntos'] e info['victoria'].
    Nivel 1: monedas fijas. Recompensa escalar:
        - oro +3, cobre +1, envenenada -5 (cada moneda una sola vez)
        - llegar a la meta: recompensa_meta (+10) y acaba la partida
    Nivel 2: además, umbral de puntos y castigo por tiempo:
        - meta con puntos >= umbral: +10; con menos: recompensa_meta_sin_umbral (-5)
        - acabar los pasos sin llegar a la meta: recompensa_tiempo (-10), truncada
    Todos los niveles: penalizacion_paso en cada paso (0 por defecto;
        en el estudio extra se usan 0, -0.05, -0.1, -0.25 y -0.5).
    Interruptor lava_mortal (False por defecto: la lava es pared de Four Room).
        Con True, intentar moverse a una lava acaba la partida con recompensa_lava (-10),
        sin victoria y sin cambiar los puntos. Añade info['lava'].
    """
    def __init__(self, environment, params={}, render_mode=None):
        super().__init__(environment)
        self.nivel = params.get('nivel', 1)
        self.recompensa_meta = params.get('recompensa_meta', 10.0)
        self.recompensa_meta_sin_umbral = params.get('recompensa_meta_sin_umbral', -5.0)
        self.recompensa_tiempo = params.get('recompensa_tiempo', -10.0)
        self.umbral_puntos = params.get('umbral_puntos', 5)
        self.penalizacion_paso = params.get('penalizacion_paso', 0.0)
        self.lava_mortal = params.get('lava_mortal', False)
        self.recompensa_lava = params.get('recompensa_lava', -10.0)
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
        info['victoria'] = False
        info['lava'] = False
        if self.modo_render == 'human':
            self.render()
        return obs, info

    def es_lava(self, action):
        """
        Mira si la acción llevaría al agente a una casilla de lava (X en el maze).
        Se mira antes del paso porque Four Room no mueve al agente contra una X.
        """
        four_room = self.env.unwrapped
        (fila, col), cogidas = four_room.state
        # 0 izquierda, 1 arriba, 2 derecha, 3 abajo (como en Four Room)
        movimientos = {0: (0, -1), 1: (-1, 0), 2: (0, 1), 3: (1, 0)}
        fila += movimientos[action][0]
        col += movimientos[action][1]
        filas, columnas = four_room.maze.shape
        # salir del mapa no es lava: Four Room deja al agente donde está
        if fila < 0 or fila >= filas or col < 0 or col >= columnas:
            return False
        return four_room.maze[fila, col] == 'X'

    def step(self, action):
        # con lava_mortal = False no se llama a es_lava y lava es siempre False
        lava = self.lava_mortal and self.es_lava(action)
        obs, reward_vec, terminated, truncated, info = self.env.step(action)
        # victoria: llegar a la meta (terminated) con puntos >= umbral (nivel 1: sin umbral).
        # Si solo se agota el tiempo (truncated sin meta) no es victoria;
        # si llega a la meta justo en el último paso, sí cuenta.
        victoria = False
        if lava:
            # pisa lava: acaba la partida y los puntos no cambian.
            # Si coincide con el último paso (truncated), gana la lava: no se suma recompensa_tiempo.
            reward = self.recompensa_lava
            terminated = True
        elif terminated:
            # Four Room da [1, 1, 1] en la meta: se sustituye por la recompensa de meta
            if self.nivel >= 2 and self.puntos < self.umbral_puntos:
                reward = self.recompensa_meta_sin_umbral
            else:
                reward = self.recompensa_meta
                victoria = True
        else:
            # vector (oro, cobre, envenenada) -> valor en puntos de la moneda cogida
            reward = float(np.dot(VALORES_MONEDAS, reward_vec))
            self.puntos += reward
            # truncated: TimeLimit corta la partida al llegar a limite_pasos sin meta
            if truncated and self.nivel >= 2:
                reward += self.recompensa_tiempo
        # se suma en todos los pasos, también en la meta, la lava y el tiempo agotado
        reward += self.penalizacion_paso
        info['puntos'] = self.puntos
        info['victoria'] = victoria
        info['lava'] = lava
        if self.modo_render == 'human':
            self.render()
        return obs, reward, terminated, truncated, info


def make_env(params={}, render_mode=None):
    """
    Crea Four Room con nuestro mapa y le pone el wrapper.
    Four Room va sin render (su ventana solo muestra 13 filas); dibuja el wrapper.
    limite_pasos: nivel 1 -> 200 (el de Four Room), nivel 2 -> 50, salvo que el YAML diga otro.
    """
    nivel = params.get('nivel', 1)
    limite_pasos = params.get('limite_pasos', 200 if nivel == 1 else 50)
    maze = mapa_a_maze(MAPA)
    # max_episode_steps: el TimeLimit de gymnasium marca truncated al llegar al límite
    environment = mo_gym.make("four-room-v0", maze=maze, max_episode_steps=limite_pasos)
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
    # nivel 1: llegar a la meta es victoria (no hay umbral)
    assert info['victoria']
    print('Ruta a mano OK')
    print('Pasos:', len(ruta), '| Recompensa total:', total_reward, '| Puntos:', info['puntos'],
          '| Estado final:', state)
    environment.close()


def jugar_ruta(ruta, params):
    """
    Juega una ruta de (acción, recompensa esperada) y comprueba cada recompensa con assert.
    Devuelve la recompensa total, el último terminated/truncated, los puntos y si es victoria.
    """
    environment = make_env(params=params)
    state, info = environment.reset(seed=0)
    total_reward = 0
    for i, (action, reward_esperada) in enumerate(ruta):
        state, reward, terminated, truncated, info = environment.step(action)
        total_reward += reward
        assert reward == reward_esperada, f'Paso {i}: recompensa {reward}, esperada {reward_esperada}'
        # solo el último paso puede acabar la partida
        if i < len(ruta) - 1:
            assert not (terminated or truncated), f'Paso {i}: la partida acaba antes de tiempo'
    environment.close()
    return total_reward, terminated, truncated, info['puntos'], info['victoria']


def test_nivel2():
    """
    Comprobación de cordura del nivel 2 (umbral 5, límite 50 pasos).
    Acciones: 0 izquierda, 1 arriba, 2 derecha, 3 abajo.
    """
    # Tramo común: oro (15,0) +3, cobre (11,1) +1, cobre (5,0) +1 y sube a (3,3). 30 pasos, 5 puntos.
    tramo = [(0, 0), (1, 0), (1, 0), (0, 0)]           # (17,3) -> (15,1)
    tramo += [(0, 3)]                                  # (15,0) oro +3
    tramo += [(2, 0)] * 3 + [(1, 0)] * 2 + [(0, 0)]    # -> (13,2)
    tramo += [(1, 0)] * 2                              # -> (11,2)
    tramo += [(0, 1)]                                  # (11,1) cobre +1
    tramo += [(0, 0)] + [(1, 0)] * 4                   # -> (7,0)
    tramo += [(2, 0)] * 2 + [(1, 0)] * 2 + [(0, 0)]    # -> (5,1)
    tramo += [(0, 1)]                                  # (5,0) cobre +1
    tramo += [(2, 0)] * 3 + [(1, 0)] * 2               # -> (3,3)
    params = {'nivel': 2, 'umbral_puntos': 5, 'limite_pasos': 50}

    # 1) Meta con 5 puntos: rodea la envenenada por (3,4)-(0,4). 36 pasos.
    ruta = tramo + [(2, 0)] + [(1, 0)] * 3 + [(0, 0)]   # -> (0,3)
    ruta += [(0, 10)]                                   # (0,2) meta con umbral +10
    total, terminated, truncated, puntos, victoria = jugar_ruta(ruta, params)
    assert terminated and puntos == 5 and total == 15 and victoria
    print('Meta con umbral OK | Pasos:', len(ruta), '| Recompensa:', total, '| Puntos:', puntos)

    # 2) Meta con 0 puntos: pisa la envenenada (2,3). 34 pasos.
    ruta = tramo + [(1, -5)]                            # (2,3) envenenada -5
    ruta += [(1, 0), (1, 0)]                            # -> (0,3)
    ruta += [(0, -5)]                                   # (0,2) meta sin umbral -5
    total, terminated, truncated, puntos, victoria = jugar_ruta(ruta, params)
    assert terminated and puntos == 0 and total == -5 and not victoria
    print('Meta sin umbral OK | Pasos:', len(ruta), '| Recompensa:', total, '| Puntos:', puntos)

    # 3) No llega a la meta: 50 pasos chocando con la lava de arriba (no se mueve).
    ruta = [(1, 0)] * 49 + [(1, -10)]                   # paso 50: castigo por tiempo -10
    total, terminated, truncated, puntos, victoria = jugar_ruta(ruta, params)
    assert truncated and not terminated and total == -10 and not victoria
    print('Límite de pasos OK | Pasos:', len(ruta), '| Recompensa:', total, '| Puntos:', puntos)

    # 4) Meta justo en el paso 50: 14 pasos chocando con la lava + ruta 1 (36 pasos).
    #    TimeLimit marca terminated y truncated a la vez; cuenta como meta (+10, sin el -10).
    ruta = [(1, 0)] * 14 + tramo + [(2, 0)] + [(1, 0)] * 3 + [(0, 0)] + [(0, 10)]
    total, terminated, truncated, puntos, victoria = jugar_ruta(ruta, params)
    assert len(ruta) == 50 and terminated and truncated and total == 15 and victoria
    print('Meta en el paso 50 OK | Pasos:', len(ruta), '| Recompensa:', total, '| Puntos:', puntos)

    # 5) Ruta 1 con penalización por paso -0.5: cada recompensa baja 0.5.
    ruta = tramo + [(2, 0)] + [(1, 0)] * 3 + [(0, 0)] + [(0, 10)]
    ruta = [(action, reward - 0.5) for action, reward in ruta]
    params_pen = dict(params, penalizacion_paso=-0.5)
    total, terminated, truncated, puntos, victoria = jugar_ruta(ruta, params_pen)
    assert terminated and total == 15 - 0.5 * len(ruta)
    print('Penalización por paso OK | Pasos:', len(ruta), '| Recompensa:', total, '| Puntos:', puntos)


def jugar_ruta_lava(ruta, params):
    """
    Como jugar_ruta, pero devuelve también info['lava'] del último paso.
    """
    environment = make_env(params=params)
    state, info = environment.reset(seed=0)
    total_reward = 0
    for i, (action, reward_esperada) in enumerate(ruta):
        state, reward, terminated, truncated, info = environment.step(action)
        total_reward += reward
        assert reward == reward_esperada, f'Paso {i}: recompensa {reward}, esperada {reward_esperada}'
        # solo el último paso puede acabar la partida
        if i < len(ruta) - 1:
            assert not (terminated or truncated), f'Paso {i}: la partida acaba antes de tiempo'
            assert not info['lava'], f'Paso {i}: lava antes de tiempo'
    environment.close()
    return total_reward, terminated, truncated, info['puntos'], info['victoria'], info['lava']


def test_lava():
    """
    Comprobación de cordura de lava_mortal = True (nivel 2, umbral 5, límite 50 pasos).
    Acciones: 0 izquierda, 1 arriba, 2 derecha, 3 abajo.
    """
    params = {'nivel': 2, 'umbral_puntos': 5, 'limite_pasos': 50, 'lava_mortal': True}

    # 1) Desde la salida (17,3) sube a la lava (16,3): -10 y acaba.
    ruta = [(1, -10)]
    total, terminated, truncated, puntos, victoria, lava = jugar_ruta_lava(ruta, params)
    assert terminated and not truncated and lava and not victoria and total == -10 and puntos == 0
    print('Lava desde la salida OK | Pasos:', len(ruta), '| Recompensa:', total, '| Puntos:', puntos)

    # 2) Coge el oro (15,0) y sube a la lava (14,0): -10 y los puntos siguen en 3.
    ruta = [(0, 0), (1, 0), (1, 0), (0, 0), (0, 3)]     # (17,3) -> (15,0) oro +3
    ruta += [(1, -10)]                                  # (14,0) lava
    total, terminated, truncated, puntos, victoria, lava = jugar_ruta_lava(ruta, params)
    assert terminated and lava and not victoria and total == -7 and puntos == 3
    print('Lava tras una moneda OK | Pasos:', len(ruta), '| Recompensa:', total, '| Puntos:', puntos)

    # 3) Chocar con el borde no es lava: 50 pasos hacia abajo desde la fila 17 -> tiempo agotado.
    ruta = [(3, 0)] * 49 + [(3, -10)]                   # paso 50: castigo por tiempo -10
    total, terminated, truncated, puntos, victoria, lava = jugar_ruta_lava(ruta, params)
    assert truncated and not terminated and not lava and total == -10
    print('Borde no es lava OK | Pasos:', len(ruta), '| Recompensa:', total, '| Puntos:', puntos)

    # 4) Ruta 1 de test_nivel2 (no pisa lava): mismas recompensas que sin lava_mortal.
    tramo = [(0, 0), (1, 0), (1, 0), (0, 0)]           # (17,3) -> (15,1)
    tramo += [(0, 3)]                                  # (15,0) oro +3
    tramo += [(2, 0)] * 3 + [(1, 0)] * 2 + [(0, 0)]    # -> (13,2)
    tramo += [(1, 0)] * 2                              # -> (11,2)
    tramo += [(0, 1)]                                  # (11,1) cobre +1
    tramo += [(0, 0)] + [(1, 0)] * 4                   # -> (7,0)
    tramo += [(2, 0)] * 2 + [(1, 0)] * 2 + [(0, 0)]    # -> (5,1)
    tramo += [(0, 1)]                                  # (5,0) cobre +1
    tramo += [(2, 0)] * 3 + [(1, 0)] * 2               # -> (3,3)
    ruta = tramo + [(2, 0)] + [(1, 0)] * 3 + [(0, 0)] + [(0, 10)]   # -> (0,2) meta con umbral +10
    total, terminated, truncated, puntos, victoria, lava = jugar_ruta_lava(ruta, params)
    assert terminated and not lava and victoria and total == 15 and puntos == 5
    print('Ruta sin lava OK | Pasos:', len(ruta), '| Recompensa:', total, '| Puntos:', puntos)

    # 5) Lava justo en el paso 50: gana la lava (-10), sin sumar el -10 del tiempo.
    ruta = [(3, 0)] * 49 + [(1, -10)]                   # 49 choques con el borde + sube a la lava
    total, terminated, truncated, puntos, victoria, lava = jugar_ruta_lava(ruta, params)
    assert terminated and truncated and lava and not victoria and total == -10
    print('Lava en el paso 50 OK | Pasos:', len(ruta), '| Recompensa:', total, '| Puntos:', puntos)

    # 6) Con penalización por paso -0.5: lava + penalización = -10.5.
    ruta = [(1, -10.5)]
    params_pen = dict(params, penalizacion_paso=-0.5)
    total, terminated, truncated, puntos, victoria, lava = jugar_ruta_lava(ruta, params_pen)
    assert terminated and lava and total == -10.5
    print('Lava con penalización OK | Pasos:', len(ruta), '| Recompensa:', total, '| Puntos:', puntos)


def test_aleatorio(total_episodes=1000, seed=0, params={'nivel': 1}):
    """
    Agente aleatorio: juega partidas con acciones al azar.
    """
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params=params)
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
        # llega a la meta: terminated sin lava (con lava_mortal, terminated también puede ser lava)
        if terminated and not info['lava']:
            victorias += 1
    print('Agente aleatorio,', total_episodes, 'partidas,', params)
    print('Recompensa media:', np.mean(rewards), '+-', np.std(rewards))
    print('Pasos medios:', np.mean(steps))
    print('% llega a la meta:', 100 * victorias / total_episodes)
    environment.close()


if __name__ == "__main__":
    test_ruta_a_mano()
    test_nivel2()
    test_lava()
    test_aleatorio()
    test_aleatorio(params={'nivel': 2})
