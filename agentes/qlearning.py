"""
    Q-learning tabular para «El buscador de monedas».
    Copia la estructura de QLearningD (práctica 7A). El estado ya es discreto,
    así que en lugar de discretize_state se usa clave_estado.
"""
import numpy as np
from collections import defaultdict
import pickle
from libAI.epsilon_greedy import EpsilonGreedyGeom
from tqdm import tqdm


class QLearning():
    """
    Q-learning tabular (tabla Q en un diccionario)
    """
    def __init__(self, environment, params={}):
        self.env = environment
        self.action_size = self.env.action_space.n
        # importante, la tabla Q la constituye un diccionario.
        # Devuelve ceros si se solicita una clave que no existe.
        self.q_table = defaultdict(lambda: np.zeros(self.action_size))
        # Hiperparámetros
        self.alpha = params.get('alpha', 0.5)
        self.gamma = params.get('gamma', 0.99)
        self.epsilon_max = params.get('epsilon_max', 1.0)
        self.epsilon_min = params.get('epsilon_min', 0.01)
        self.epsilon_percentage = params.get('epsilon_percentage', 0.25)  # ratio de episodios para llegar a epsilon_min
        # (cada cuántos episodios se hace un test intermedio, partidas de ese test)
        self.training_tests = params.get('training_tests', (100, 10))

    def train(self, total_episodes):
        """
        Entrena total_episodes episodios con la ε-greedy de clase (EpsilonGreedyGeom).
        Devuelve 7 listas (la versión de clase devuelve 3):
          - rewards_train y epsilons: un valor por episodio (epsilons, el ε usado en ese episodio).
          - rewards_inline_test: un valor cada training_tests[0] episodios, la media de
            training_tests[1] partidas voraces.
          - victorias_train, puntos_train, pasos_train: cómo acaba cada episodio, para medir la tasa
            de victorias y los episodios hasta el umbral sin volver a jugar (Paso 7).
          - lava_train: si el episodio acabó en lava (Paso 21). Se devuelve como lista y no como
            atributo, igual que victorias_train.
        """
        epsilon_greedy = EpsilonGreedyGeom(epsilon_max=self.epsilon_max, epsilon_min=self.epsilon_min,
                                           total_episodes=total_episodes, percentage_target=self.epsilon_percentage)
        print("Training started!\n\n")
        epsilons = []
        rewards_train = []
        rewards_inline_test = []
        # cómo acaba cada episodio: victoria (True/False), puntos, pasos y lava (True/False)
        victorias_train = []
        puntos_train = []
        pasos_train = []
        lava_train = []
        avg_window = 500
        test_every, test_episodes = self.training_tests
        # Bucle de entrenamiento
        pbar = tqdm(range(total_episodes), desc='Q-learning train')
        for episode in pbar:
            state, info = self.env.reset()
            state_d = self.clave_estado(state)
            total_reward = 0
            n_steps = 0
            while True:
                # Elección de la acción con la ε-greedy
                if epsilon_greedy.random_action():
                    action = self.env.action_space.sample()  # Explorar
                else:
                    # En empates np.argmax elige la primera acción (0 = izquierda),
                    # sobre todo en estados sin visitar, donde Q vale 0
                    action = np.argmax(self.q_table[state_d])  # Explotar
                # Ejecuta la acción y observa el nuevo estado y la recompensa
                next_state, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                n_steps += 1
                next_state_d = self.clave_estado(next_state)
                # Actualiza la tabla
                # Tiempo agotado (truncated) se trata como terminal, Q(s')=0, aunque el estado no incluye
                # los pasos restantes. Es una limitación conocida.
                done = terminated or truncated
                self.update_q_table(state_d, action, next_state_d, reward, done)
                if done:
                    break
                # Pasa al estado siguiente
                state_d = next_state_d
            # tests intermedios (voraces) según training_tests
            if episode % test_every == 0:
                rewards_test_temp = self.test(test_episodes)
                rewards_inline_test.append(np.mean(rewards_test_temp))

            rewards_train.append(total_reward)
            victorias_train.append(info['victoria'])
            puntos_train.append(info['puntos'])
            pasos_train.append(n_steps)
            lava_train.append(info['lava'])
            # Reduce ε (menos exploración y más explotación con el tiempo)
            epsilons.append(epsilon_greedy.epsilon)
            epsilon_greedy.step()
            # Añade información a la barra: media móvil de las últimas 500 recompensas de entrenamiento
            pbar.set_postfix(mean_train_reward=np.mean(rewards_train[-avg_window:]),
                             epsilon=epsilon_greedy.epsilon,
                             mean_test_reward=np.mean(rewards_test_temp))
        return rewards_train, rewards_inline_test, epsilons, victorias_train, puntos_train, pasos_train, lava_train

    def update_q_table(self, state_d, action, next_state_d, reward, done):
        """
        Objetivo r + γ·max_a' Q(s', a'). Si done, Q(s') = 0.
        """
        if not done:
            # Actualiza la tabla Q con la ecuación de Bellman
            self.q_table[state_d][action] = self.q_table[state_d][action] + \
                                            self.alpha * (reward
                                                          + self.gamma * np.max(self.q_table[next_state_d]) -
                                                            self.q_table[state_d][action])
        else:
            # Actualiza la tabla Q con la ecuación de Bellman, con Q(s',a)=0
            self.q_table[state_d][action] = (self.q_table[state_d][action] + \
                                             self.alpha * (reward - self.q_table[state_d][action]))

    def test(self, total_episodes):
        """
        Test voraz (ε = 0). Devuelve la recompensa total de cada partida.
        """
        results_test = []
        for episode in range(total_episodes):
            state, info = self.env.reset()
            state_d = self.clave_estado(state)
            total_reward = 0
            while True:
                # Elección voraz de la acción
                # En empates np.argmax elige la primera acción (0 = izquierda),
                # sobre todo en estados sin visitar, donde Q vale 0
                action = np.argmax(self.q_table[state_d])  # Explotar
                # Ejecuta la acción y observa el nuevo estado y la recompensa
                next_state, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                next_state_d = self.clave_estado(next_state)
                # (no hace falta time.sleep: con render 'human' el wrapper ya espera en cada paso)
                if terminated or truncated:
                    break
                # Pasa al estado siguiente
                state_d = next_state_d
            results_test.append(total_reward)
        return results_test

    def read_model(self, filename):
        with open(filename, "rb") as f:
            raw_q_table = pickle.load(f)
        self.q_table = defaultdict(lambda: np.zeros(self.action_size), raw_q_table)

    def save_model(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)

    def clave_estado(self, state):
        """
        Convierte la observación de Four Room en la clave de la tabla Q.
        Niveles 1-2: (fila, columna, flag_moneda_1, ..., flag_moneda_8).
        """
        return tuple(int(x) for x in state)
