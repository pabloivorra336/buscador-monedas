"""
Tests del trabajo (python -m scripts.comprobar_scripts.tests). Sin pytest: solo asserts.
A) Entorno  B) Actualización de la tabla Q calculada a mano  C) Reproducibilidad
No escribe nada en results/ ni en models/.
"""
from entorno.buscador_env import make_env, jugar_ruta, test_ruta_a_mano, test_nivel2, test_lava
from agentes.qlearning import QLearning
from agentes.sarsa import SARSA
from agentes.expected_sarsa import ExpectedSARSA
import numpy as np
import random


# ---------------- A) Entorno ----------------
def tests_entorno():
    # comprobaciones de cordura de buscador_env.py (sus rutas no se copian aquí)
    test_ruta_a_mano()
    test_nivel2()
    test_lava()

    # la observación tiene 10 valores: fila, columna y 8 flags de monedas
    environment = make_env(params={'nivel': 1})
    state, info = environment.reset(seed=0)
    assert len(state) == 10, f'La observación tiene {len(state)} valores, no 10'
    assert list(state[:2]) == [17, 3] and list(state[2:]) == [0] * 8

    # lava como muro (lava_mortal=False): subir desde (17,3) no mueve al agente
    state, reward, terminated, truncated, info = environment.step(1)
    assert reward == 0 and list(state[:2]) == [17, 3] and not terminated
    environment.close()
    # lo mismo con jugar_ruta (comprueba la recompensa 0 con su assert)
    jugar_ruta([(1, 0)], {'nivel': 1})
    print('A) Entorno OK')


# ---------------- B) Actualización a mano ----------------
def crear_agente(clase):
    # alfa 0,5 y gamma 0,9; Q(s) = [0, 1, 0, 0] y Q(s') = [2, 4, 0, 0]
    environment = make_env(params={'nivel': 2})
    agente = clase(environment=environment, params={'alpha': 0.5, 'gamma': 0.9})
    agente.q_table['s'] = np.array([0.0, 1.0, 0.0, 0.0])
    agente.q_table['s2'] = np.array([2.0, 4.0, 0.0, 0.0])
    return agente


def tests_agentes():
    # Q-learning: 1 + 0,5·(1 + 0,9·4 − 1) = 2,8
    agente = crear_agente(QLearning)
    agente.update_q_table('s', 1, 's2', 1.0, False)
    assert np.isclose(agente.q_table['s'][1], 2.8), agente.q_table['s'][1]

    # SARSA con a' = 0: 1 + 0,5·(1 + 0,9·2 − 1) = 1,9
    agente = crear_agente(SARSA)
    agente.update_q_table('s', 1, 's2', 0, 1.0, False)
    assert np.isclose(agente.q_table['s'][1], 1.9), agente.q_table['s'][1]

    # Expected SARSA con ε = 0,2: π = [0,05; 0,85; 0,05; 0,05]
    # valor esperado = 0,05·2 + 0,85·4 = 3,5 → 1 + 0,5·(1 + 0,9·3,5 − 1) = 2,575
    pi = np.array([0.05, 0.85, 0.05, 0.05])
    assert np.isclose(np.sum(pi * np.array([2.0, 4.0, 0.0, 0.0])), 3.5)
    agente = crear_agente(ExpectedSARSA)
    agente.epsilon = 0.2
    agente.update_q_table('s', 1, 's2', 1.0, False)
    assert np.isclose(agente.q_table['s'][1], 2.575), agente.q_table['s'][1]

    # Caso done (Q(s') = 0) con r = 2: 1 + 0,5·(2 − 1) = 1,5 en los tres
    for clase in (QLearning, SARSA, ExpectedSARSA):
        agente = crear_agente(clase)
        if clase == SARSA:
            agente.update_q_table('s', 1, 's2', 0, 2.0, True)
        else:
            agente.update_q_table('s', 1, 's2', 2.0, True)
        assert np.isclose(agente.q_table['s'][1], 1.5), (clase.__name__, agente.q_table['s'][1])
    print('B) Actualizaciones a mano OK')


# ---------------- C) Reproducibilidad ----------------
def entrenar(clase, seed, total_episodes=200):
    # siembra igual que train_test de buscador_train.py
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params={'nivel': 2})
    environment.action_space.seed(seed)
    environment.reset(seed=seed)
    agente = clase(environment=environment)
    agente.train(total_episodes=total_episodes)
    environment.close()
    return dict(agente.q_table)


def tablas_iguales(q1, q2):
    # mismas claves y mismos valores en las dos tablas
    if set(q1.keys()) != set(q2.keys()):
        return False
    for clave in q1:
        if not np.array_equal(q1[clave], q2[clave]):
            return False
    return True


def tests_reproducibilidad(seed=0):
    for clase in (QLearning, SARSA, ExpectedSARSA):
        # misma semilla -> tablas Q iguales
        q1 = entrenar(clase, seed)
        q2 = entrenar(clase, seed)
        assert tablas_iguales(q1, q2), clase.__name__ + ': misma semilla y tablas distintas'
        # semillas distintas (1 y 2) -> tablas Q distintas (la semilla tiene efecto)
        q_s1 = entrenar(clase, 1)
        q_s2 = entrenar(clase, 2)
        assert not tablas_iguales(q_s1, q_s2), clase.__name__ + ': semillas 1 y 2 dan la misma tabla'
        print('C) Reproducibilidad OK:', clase.__name__, '|', len(q1), 'estados',
              '| semillas 1 y 2:', len(q_s1), 'y', len(q_s2), 'estados, tablas distintas')


if __name__ == "__main__":
    tests_entorno()
    tests_agentes()
    tests_reproducibilidad()
    print('TODOS LOS TESTS OK')
