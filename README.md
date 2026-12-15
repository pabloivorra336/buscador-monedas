# El buscador de monedas

**Trabajo de aprendizaje por refuerzo** · Introducción a la Inteligencia Artificial
Universidad Miguel Hernández (UMH) · Grado en Ciencia de Datos e Inteligencia Artificial · Curso 2026/27
Autor: **Pablo Ivorra Lidón**

## Resumen

Un aventurero cruza un mapa de 18 × 6 casillas entre paredes de lava. Recoge monedas (oro +3, cobre +1, envenenada −5) y debe llegar a la meta. En el nivel 2 solo gana si llega con al menos 5 puntos y en 50 pasos como máximo.

El agente aprende **qué monedas coger y por qué camino ir**. Las envenenadas son atajos: el camino más corto a la meta (24 pasos) las pisa las dos, y esquivarlas cuesta 28 pasos.

- **Entorno:** `four-room-v0` de [MO-Gymnasium](https://github.com/Farama-Foundation/MO-Gymnasium) 1.3.2, con el mapa propio. Encima va un *wrapper* pequeño (`entorno/buscador_env.py`) que cambia las recompensas y los finales de partida. El dibujo del mapa es propio (`entorno/render.py`), porque la ventana de Four Room solo muestra 13 filas.
- **Métodos** (tabulares, programados a mano siguiendo la estructura de las prácticas de clase): Q-learning, SARSA y Expected SARSA.
- **Agentes de referencia (baselines):** aleatorio y heurístico (camino más corto a la meta, sin mirar las monedas).

```
LLM..L    0      Leyenda
O.L..L    1      .  suelo
L.LV.L    2      L  lava (pared)
L....L    3      I  inicio
LLL.LL    4      M  meta
C...LL    5      O  oro (+3)
LL.L.O    6      C  cobre (+1)
...L.L    7      V  envenenada (−5)
.L.L.L    8
.L...L    9
.LLL.L   10
.C.LV.   11
.L.L..   12
.L...L   13
LLL.LL   14
O....C   15
LL.L.L   16
...I..   17
```

3 oros, 3 cobres y 2 envenenadas. El mapa está en `entorno/mapa.py`.

---

## 1. El problema como MDP

| Elemento | Definición (lo implementado) |
|---|---|
| **Estado** | Observación de Four Room: `(fila, columna, f1, …, f8)`. Cada `fi` vale 1 si la moneda *i* ya se ha cogido y 0 si no; las 8 monedas van ordenadas por columnas. La clave de la tabla Q es `tuple(obs)` (`clave_estado` en cada agente). Estado discreto. |
| **Acciones** | 4, deterministas: 0 = izquierda, 1 = arriba, 2 = derecha, 3 = abajo. Si el movimiento choca con la lava o el borde, el agente se queda donde está. |
| **Transiciones** | Deterministas. Cada moneda se cobra una sola vez. |
| **Recompensa: monedas** | Oro +3, cobre +1, envenenada −5. No acaban la partida. |
| **Recompensa: meta** | Nivel 1: +10. Nivel 2: +10 si los puntos ≥ umbral (5); −5 si no. Four Room da `[1, 1, 1]` en la meta; el wrapper lo sustituye por este valor. |
| **Recompensa: tiempo** | Nivel 2: −10 si se llega al límite de pasos sin alcanzar la meta. Nivel 1: sin castigo. |
| **Recompensa: cada paso** | `penalizacion_paso` (0 por defecto; −0,5 para el estudio de recompensas). Se suma en todos los pasos, también en el último. |
| **Puntos** | Suma de las monedas cogidas. Solo sirven para el umbral; el +10 de la meta no cuenta. |
| **Fin de episodio** | `terminated` al pisar la meta. |
| **Truncamiento** | `truncated` al llegar a `limite_pasos` (`TimeLimit` de Gymnasium): 200 en nivel 1, 50 en nivel 2. Si la meta se alcanza justo en el último paso, cuenta como meta. En la actualización, el truncamiento se trata como final: Q(s′) = 0 (igual en los tres métodos). |
| **Factor de descuento γ** | Hiperparámetro del YAML (0,99 por defecto). Se elige con el barrido α–γ. |

**Niveles** (parámetro `nivel` del YAML):

| Nivel | Reglas | YAML |
|---|---|---|
| 1 | Monedas fijas. Meta +10. Límite de 200 pasos sin castigo. | `configs/base.yaml` |
| 2 | Nivel 1 + umbral de 5 puntos + límite de 50 pasos con −10. | `configs/nivel2*.yaml`, `configs/fino_*.yaml` |

Limitación conocida: los pasos restantes no forman parte del estado.

---

## 2. Métodos

Los tres agentes (`agentes/`) copian la estructura de la clase `QLearningD` de la práctica 7A:
- tabla Q en un `defaultdict`;
- exploración ε-greedy con `EpsilonGreedyGeom` (`libAI/epsilon_greedy.py`): ε baja de forma geométrica de 1,0 a 0,01 en el 25 % de los episodios y después se queda en 0,01;
- tests voraces intermedios cada 100 episodios (10 partidas);
- métodos `train`, `update_q_table`, `test`, `save_model` y `read_model`.

Solo cambia el objetivo de la actualización Q(s, a) ← Q(s, a) + α·[objetivo − Q(s, a)]:

| Método | Objetivo | Tipo | Archivo |
|---|---|---|---|
| **Q-learning** (Watkins y Dayan, 1992) | r + γ · maxₐ′ Q(s′, a′) | *off-policy* | `agentes/qlearning.py` |
| **SARSA** (Sutton y Barto, 2018) | r + γ · Q(s′, a′), con a′ elegida con la ε-greedy **antes** de actualizar | *on-policy* | `agentes/sarsa.py` |
| **Expected SARSA** (van Seijen et al., 2009; Sutton y Barto, 2018) | r + γ · Σₐ′ π(a′ \| s′) · Q(s′, a′), con π la ε-greedy actual | *on-policy* (π es la política que se sigue) | `agentes/expected_sarsa.py` |

Expected SARSA no se vio en clase. En `expected_sarsa.py` π da ε/4 a cada acción y 1 − ε más a la acción voraz.

**Agentes de referencia** (no aprenden; solo tienen `test`):
- `agentes/aleatorio.py`: acción al azar en cada paso.
- `agentes/heuristico.py`: búsqueda en anchura (BFS) desde la meta y, en cada paso, la acción que acerca un paso a la meta. Ignora las monedas. Su ruta tiene 24 pasos y pisa las dos envenenadas: −15 en nivel 2 (siempre igual).

---

## 3. Protocolo experimental

- **Entorno de los experimentos:** nivel 2, umbral 5, límite de 50 pasos, `penalizacion_paso: 0`.
- **Criterio de parada fijado de antemano:** **20000 episodios** de entrenamiento en todos los métodos.
- **Evaluación:** separada del entrenamiento y **voraz** (ε = 0), 100 partidas. En los niveles 1 y 2 el entorno es determinista, así que las 100 partidas voraces dan lo mismo; se mantienen 100 para usar el mismo protocolo en todos los casos.
- **Semillas fijas:** `random.seed`, `np.random.seed`, `env.action_space.seed` y `env.reset(seed=...)`.
- **Mismas condiciones** para los tres métodos (mismo entorno, episodios, rejilla y semillas).

**Barrido de hiperparámetros** (`buscador_train_opt.py`, como `taxi_q_learning_train_opt.py` de la práctica 6). Para cada (α, γ) y cada semilla se entrena un agente nuevo y se evalúa en voraz. El mapa de calor muestra la media de las semillas.

| Barrido | α | γ | Semillas | Ejecuciones por método | YAML |
|---|---|---|---|---|---|
| Grueso | 0,1 · 0,3 · 0,5 · 0,7 · 0,9 | 0,5 · 0,7 · 0,9 · 0,95 · 0,99 | 0, 1, 2 | 75 | `configs/nivel2.yaml`, `configs/nivel2_sarsa.yaml`, `configs/nivel2_expected_sarsa.yaml` |
| Fino | 0,02 · 0,05 · 0,1 · 0,2 · 0,3 | 0,9 · 0,95 · 0,97 · 0,99 · 0,995 | 0, 1, 2, 3, 4 | 125 | `configs/fino_qlearning.yaml`, `configs/fino_sarsa.yaml`, `configs/fino_expected_sarsa.yaml` |

El barrido fino se amplía hacia α bajo porque, en el grueso, el mejor α de Q-learning y de SARSA fue 0,1, el borde de la rejilla.

- **Hiperparámetros finales de cada método:** *pendiente* (se eligen con el barrido fino).
- **Semillas de la comparación final:** *pendiente*.

---

## 4. Resultados

> **Pendiente.** Se completará cuando terminen el barrido fino y la comparación final.

| Método | α | γ | Retorno voraz (media ± desv.) | % victorias | % derrotas por tiempo | Puntos medios | Pasos medios | Episodios hasta el umbral | Tiempo de entrenamiento |
|---|---|---|---|---|---|---|---|---|---|
| Q-learning | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* |
| SARSA | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* |
| Expected SARSA | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* |
| Aleatorio | — | — | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | — | — |
| Heurístico | — | — | *pendiente* | *pendiente* | *pendiente* | *pendiente* | *pendiente* | — | — |

Nota: «Episodios hasta el umbral» usa un umbral de rendimiento que se fija **antes** del experimento final, no a la vista de los resultados.

---

## 5. Instalación

Probado en Windows 11, **solo CPU**: Intel Core Ultra 7 258V, 32 GB de RAM. No hace falta GPU.

```bash
git clone https://github.com/pabloivorra336/buscador-monedas
cd buscador-monedas
conda create -n buscador python=3.11
conda activate buscador
pip install -r requirements.txt
```

`requirements.txt` tiene las versiones exactas (entre otras `mo-gymnasium==1.3.2`, `gymnasium==1.4.0`, `numpy==2.4.6`, `pygame==2.6.1`, `matplotlib==3.11.2`, `plotly==7.2.0`, `PyYAML==6.0.4`, `tqdm==4.70.1`).

Si `conda activate` falla en la terminal, cualquier comando se puede lanzar así:

```bash
conda run -n buscador python <archivo>.py
```

**Todos los scripts se ejecutan desde la raíz del repositorio** (importan `entorno/`, `agentes/` y `libAI/` como paquetes, y leen `configs/`).

**Prueba rápida** (unos segundos): comprobaciones de cordura del entorno. Recorre rutas escritas a mano y verifica con `assert` cada recompensa de la tabla del MDP: monedas, meta con y sin umbral, límite de 50 pasos, meta en el paso 50 y penalización por paso. Después juega 1000 partidas aleatorias en nivel 1 y en nivel 2.

```bash
python -m entorno.buscador_env
```

Debe imprimir `Ruta a mano OK`, `Meta con umbral OK`, `Meta sin umbral OK`, `Límite de pasos OK`, `Meta en el paso 50 OK` y `Penalización por paso OK`.

---

## 6. Cómo reproducir

Cada experimento queda definido por su YAML (`configs/`), que incluye la semilla. Los tiempos son los medidos en el equipo de arriba.

| Comando | Qué hace / qué genera | Tiempo aprox. |
|---|---|---|
| `python -m entorno.buscador_env` | Comprobaciones de cordura del entorno + agente aleatorio (salida por consola). | segundos |
| `python -m entorno.render` | Abre la ventana y dibuja la ruta a mano de la comprobación de cordura (47 pasos a 4 por segundo). | ~15 s |
| `python -m agentes.aleatorio` | Agente aleatorio, 100 partidas en nivel 1 y 2 (consola). | segundos |
| `python -m agentes.heuristico` | Agente heurístico, 100 partidas en nivel 1 y 2 (consola). | segundos |
| `python buscador_train.py configs/base.yaml` | Entrena Q-learning en nivel 1 (20000 episodios). Guarda `models/qtable_qlearning_nivel1.pkl` y `results/train_qlearning_nivel1_semilla0_<fecha>.json`; muestra las curvas. | ~15 s |
| `python buscador_train.py configs/nivel2.yaml` | Igual, en nivel 2. Además hace el test voraz y el de los dos baselines, y lo guarda todo en el JSON. | ~25 s |
| `python buscador_train.py configs/nivel2_sarsa.yaml` | Igual, con SARSA (`models/qtable_sarsa_nivel2.pkl`). | ~25 s |
| `python buscador_train.py configs/nivel2_expected_sarsa.yaml` | Igual, con Expected SARSA (`models/qtable_expected_sarsa_nivel2.pkl`). | ~25 s |
| `python buscador_test.py configs/nivel2.yaml` | Carga el modelo `models/qtable_<agente>_nivel<n>.pkl` del YAML y hace el test voraz (`total_episodes_test` partidas); muestra la gráfica. | segundos |
| `python buscador_test_human.py configs/nivel2.yaml` | Modo humano: juegas tú con las mismas reglas y el mismo wrapper que el agente. | — |
| `python buscador_train_opt.py configs/nivel2.yaml` | Barrido grueso α–γ de Q-learning (75 ejecuciones). Genera `results/barrido_qlearning_nivel2_<fecha>.json` y `figuras/barrido_qlearning_nivel2.png`. | ~20 min |
| `python buscador_train_opt.py configs/nivel2_sarsa.yaml` | Barrido grueso de SARSA. | ~20 min |
| `python buscador_train_opt.py configs/nivel2_expected_sarsa.yaml` | Barrido grueso de Expected SARSA. | ~25 min |
| `python buscador_train_opt.py configs/fino_qlearning.yaml` | Barrido fino de Q-learning (125 ejecuciones). Genera `results/barrido_qlearning_nivel2_fino_<fecha>.json` y `figuras/barrido_qlearning_nivel2_fino.png`. | ~25 min |
| `python buscador_train_opt.py configs/fino_sarsa.yaml` | Barrido fino de SARSA. | ~25 min (estimado) |
| `python buscador_train_opt.py configs/fino_expected_sarsa.yaml` | Barrido fino de Expected SARSA. | ~30 min (estimado) |
| `python plot_policy.py qlearning 2` | Juega una partida voraz con el modelo guardado y dibuja la ruta sobre el mapa: `figuras/ruta_qlearning_nivel2.png`. Argumentos: agente (`qlearning`, `sarsa`, `expected_sarsa`) y nivel (1 o 2). | segundos |
| `python plot_results_html.py` | Lee todos los `results/train_*.json` y genera `results/buscador_train.html` (tabla, curvas de entrenamiento con los baselines y ε). Necesita haber ejecutado antes `buscador_train.py`. | segundos |

Notas:
- `buscador_train.py`, `buscador_test.py` y `buscador_test_human.py` usan `configs/base.yaml` si no se les pasa YAML; `buscador_train_opt.py` usa `configs/nivel2.yaml`.
- Al final, `buscador_train.py`, `buscador_test.py` y `buscador_train_opt.py` abren una ventana de matplotlib; el script termina al cerrarla (los JSON, modelos y PNG ya están guardados antes).
- El nombre del modelo solo depende de agente y nivel: **volver a entrenar sobrescribe el `.pkl`**.
- Los tiempos de los barridos son la suma de los tiempos guardados en sus JSON (entrenamiento + test). Cada ejecución tarda entre unos 10 y 50 s; las combinaciones que aprenden mal tardan más, porque juegan partidas de 50 pasos.
- **Ver al agente jugando:** en `buscador_test.py`, cambiar `render_mode = None` por `render_mode = 'human'` (líneas 19–20). Se abre la ventana con el mapa (4 pasos por segundo).

**Modo humano** (`buscador_test_human.py`):

| Tecla | Acción |
|---|---|
| ← | izquierda (0) |
| ↑ | arriba (1) |
| → | derecha (2) |
| ↓ | abajo (3) |
| R | reiniciar la partida |
| Esc (o cerrar la ventana) | salir |

Un movimiento por pulsación: mantener la tecla pulsada no repite. La consola muestra las reglas del nivel y, en cada paso, la recompensa y los puntos. Al acabar, cómo termina la partida (meta con o sin umbral, o límite de pasos), la recompensa total, los puntos y los pasos. Después la partida se reinicia sola.

---

## 7. Estructura de carpetas

```
buscador-monedas/
├── README.md                     este archivo
├── requirements.txt              paquetes con versiones exactas
├── .gitignore                    archivos que no se suben
├── configs/
│   ├── base.yaml                 nivel 1, Q-learning
│   ├── nivel2.yaml               nivel 2, Q-learning + barrido grueso
│   ├── nivel2_sarsa.yaml         nivel 2, SARSA + barrido grueso
│   ├── nivel2_expected_sarsa.yaml  nivel 2, Expected SARSA + barrido grueso
│   ├── fino_qlearning.yaml       barrido fino de Q-learning
│   ├── fino_sarsa.yaml           barrido fino de SARSA
│   └── fino_expected_sarsa.yaml  barrido fino de Expected SARSA
├── entorno/
│   ├── __init__.py
│   ├── mapa.py                   mapa, traducción a Four Room y valor de las monedas
│   ├── buscador_env.py           make_env (Four Room + wrapper) y comprobaciones de cordura
│   └── render.py                 dibujo propio del mapa entero con pygame
├── agentes/
│   ├── __init__.py
│   ├── qlearning.py              clase QLearning
│   ├── sarsa.py                  clase SARSA
│   ├── expected_sarsa.py         clase ExpectedSARSA
│   ├── aleatorio.py              baseline aleatorio
│   └── heuristico.py             baseline heurístico (camino más corto)
├── libAI/                        copia sin cambios de la librería de clase
│   ├── __init__.py
│   ├── epsilon_greedy.py         EpsilonGreedyGeom y otras ε-greedy
│   └── results.py                clase Results de clase (no la usa este proyecto)
├── buscador_train.py             entrenar un agente (como lunar_lander_train.py)
├── buscador_test.py              test voraz de un modelo guardado (como lunar_lander_test.py)
├── buscador_test_human.py        modo humano con el teclado (como lunar_lander_test_human.py)
├── buscador_train_opt.py         barrido α–γ con mapa de calor (como taxi_q_learning_train_opt.py)
├── plot_results_html.py          informe HTML de los entrenamientos (como el de la práctica 7B)
├── plot_policy.py                figura de la ruta voraz sobre el mapa
├── models/                       tablas Q entrenadas (.pkl)
├── results/                      resultados en bruto (.json)
└── figuras/                      figuras para la memoria (.png)
```

---

## 8. Figuras

| Archivo | Qué muestra |
|---|---|
| `figuras/barrido_qlearning_nivel2.png` | Barrido grueso de Q-learning, nivel 2: mapa de calor de la recompensa media del test voraz para cada (α, γ), media de 3 semillas. |
| `figuras/barrido_sarsa_nivel2.png` | Igual, para SARSA. |
| `figuras/barrido_expected_sarsa_nivel2.png` | Igual, para Expected SARSA. |
| `figuras/barrido_<agente>_nivel2_fino.png` | Barrido fino: igual, con la rejilla fina y 5 semillas. *Pendiente* (se generan al terminar el barrido fino). |
| `figuras/ruta_qlearning_nivel2.png` | Ruta voraz de Q-learning en nivel 2 sobre el mapa: una flecha numerada por paso; una «x» si choca con la lava. El título da pasos, recompensa total y puntos. |
| Curvas de aprendizaje con baselines, ε, comparación final y estudio de `penalizacion_paso` | *Pendiente.* |

---

## 9. Qué se sube al repositorio

- **Modelos entrenados** (`models/*.pkl`): las tablas Q ocupan poco (unos 30–60 KB) y permiten repetir el test y las figuras sin volver a entrenar.
- **Resultados en bruto** (`results/*.json`): cada JSON guarda la configuración completa (YAML + semilla) y los datos sin procesar: recompensas por episodio, tests intermedios, ε, test voraz, baselines y tiempos (entrenamiento) o, en los barridos, α, γ, semilla, recompensas del test y tiempo de cada ejecución.
- **Figuras** (`figuras/*.png`).
- **No se sube** `referencia_clase/` (código de clase solo para consultar), según `.gitignore`.

---

## 10. Referencias

- Sutton, R. S. y Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2.ª ed.). MIT Press.
- van Seijen, H., van Hasselt, H., Whiteson, S. y Wiering, M. (2009). A theoretical and empirical analysis of Expected Sarsa. En *2009 IEEE Symposium on Adaptive Dynamic Programming and Reinforcement Learning (ADPRL)*, pp. 177–184.
- Watkins, C. J. C. H. y Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.
- Felten, F., Alegre, L. N., Nowé, A., Bazzan, A. L. C., Talbi, E. G., Danoy, G. y da Silva, B. C. (2023). A Toolkit for Reliable Benchmarking and Research in Multi-Objective Reinforcement Learning. En *Proceedings of the 37th Conference on Neural Information Processing Systems (NeurIPS 2023)*. (Cita que pide el README de MO-Gymnasium.)
- Material de las prácticas 6, 7A y 7B y del Tema 6 de Introducción a la IA (UMH).

**Uso de IA:** declarado en la memoria.
