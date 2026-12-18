# El buscador de monedas

**Trabajo de aprendizaje por refuerzo** · Introducción a la Inteligencia Artificial
Universidad Miguel Hernández (UMH) · Grado en Ciencia de Datos e Inteligencia Artificial · Curso 2026/27
Autor: **Pablo Ivorra Lidón**

---

## 1. El proyecto

Un aventurero cruza un mapa de 18 × 6 casillas entre paredes de lava. Recoge monedas (oro +3, cobre +1, envenenada −5) y debe llegar a la meta. El juego es «El buscador de monedas». Se construye sobre el entorno `four-room-v0` de MO-Gymnasium, con una envoltura (*wrapper*) propia. Los experimentos usan el **nivel 2**: solo se gana si se llega con al menos 5 puntos y en 50 pasos como máximo. Es el juego que describe la memoria, que no habla de niveles (ver «Niveles» en el apartado 1.1).

El agente aprende **qué monedas coger y por qué camino ir**. Las envenenadas son atajos: el camino más corto a la meta (24 pasos) las pisa las dos, y esquivarlas cuesta 28 pasos.

| Método | Qué guarda | Diferencia |
|---|---|---|
| **Q-learning** | Tabla Q: para cada estado, un valor por acción (4). | Actualiza con la **mejor** acción del estado siguiente (*off-policy*). |
| **SARSA** | La misma tabla Q. | Actualiza con la acción que **de verdad** elige después con la ε-greedy (*on-policy*). |
| **Expected SARSA** | La misma tabla Q. | Actualiza con la **media** de las acciones siguientes, pesada por la ε-greedy. |

**Resultados clave** (test voraz, 10 semillas; el máximo posible es 19):
- Q-learning: **16,50** ± 0,85 de media; gana el 100 % de las partidas.
- SARSA: **16,60** ± 0,97 de media; gana el 100 % de las partidas.
- Expected SARSA: **14,80** ± 6,03 de media; gana el 90 % (una semilla de diez no gana).
- Los agentes **no generalizan**: en mapas con las monedas cambiadas de tipo o de sitio casi nunca ganan (`results/tabla_generalizacion.md`).

**Memoria:** [`memoria/memoria.pdf`](memoria/memoria.pdf).

**Detalles del juego y del entorno:**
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

### 1.1. El problema como MDP

| Elemento | Definición (lo implementado) |
|---|---|
| **Estado** | Observación de Four Room: `(fila, columna, f1, …, f8)`. Cada `fi` vale 1 si la moneda *i* ya se ha cogido y 0 si no; las 8 monedas van ordenadas por columnas. La clave de la tabla Q es `tuple(obs)` (`clave_estado` en cada agente). Estado discreto. |
| **Acciones** | 4, deterministas: 0 = izquierda, 1 = arriba, 2 = derecha, 3 = abajo. Si el movimiento choca con la lava o el borde, el agente se queda donde está. |
| **Transiciones** | Deterministas. Cada moneda se cobra una sola vez. |
| **Recompensa: monedas** | Oro +3, cobre +1, envenenada −5. No acaban la partida. |
| **Recompensa: meta** | Nivel 1: +10. Nivel 2: +10 si los puntos ≥ umbral (5); −5 si no. Four Room da `[1, 1, 1]` en la meta; el wrapper lo sustituye por este valor. |
| **Recompensa: tiempo** | Nivel 2: −10 si se llega al límite de pasos sin alcanzar la meta. Nivel 1: sin castigo. |
| **Recompensa: cada paso** | `penalizacion_paso` (0 por defecto). En el estudio de recompensas: −0,05, −0,1, −0,25 y −0,5. Se suma en todos los pasos, también en el último. |
| **Recompensa: lava** | Solo con `lava_mortal: true`: la lava deja de ser pared; intentar entrar en ella acaba la partida con −10 (`recompensa_lava`). |
| **Puntos** | Suma de las monedas cogidas. Solo sirven para el umbral; el +10 de la meta no cuenta. |
| **Fin de episodio** | `terminated` al pisar la meta (o la lava, si `lava_mortal: true`). |
| **Truncamiento** | `truncated` al llegar a `limite_pasos` (`TimeLimit` de Gymnasium): 200 en nivel 1, 50 en nivel 2. Si la meta se alcanza justo en el último paso, cuenta como meta. En la actualización, el truncamiento se trata como final: Q(s′) = 0 (igual en los tres métodos). |
| **Factor de descuento γ** | Hiperparámetro del YAML (0,99 por defecto). Se elige con el barrido α–γ. |

**Niveles** (parámetro `nivel` del YAML). La memoria solo usa el nivel 2; el nivel 1 es una versión más sencilla que se usa en pruebas y comprobaciones:

| Nivel | Reglas | YAML |
|---|---|---|
| 1 | Monedas fijas. Meta +10. Límite de 200 pasos sin castigo. | `configs/base.yaml` |
| 2 | Nivel 1 + umbral de 5 puntos + límite de 50 pasos con −10. | `configs/nivel2*.yaml`, `configs/fino_*.yaml`, `configs/final.yaml` y los de las variantes |

Limitación conocida: los pasos restantes no forman parte del estado.

### 1.2. Métodos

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

## 2. Instalación y uso básico

Probado en **Windows 11** con **Python 3.11** (3.11.18), solo CPU.

### 2.1. Instalar

**Opción A: conda** (la usada en el trabajo):

```bash
git clone https://github.com/pabloivorra336/buscador-monedas
cd buscador-monedas
conda create -n buscador python=3.11
conda activate buscador
pip install -r requirements.txt
```

Si `conda activate` falla en PowerShell, abre **Anaconda Prompt** (menú Inicio) y escribe ahí los mismos comandos.

**Opción B: venv** (Windows, sin conda; necesita Python 3.11 instalado):

```bash
git clone https://github.com/pabloivorra336/buscador-monedas
cd buscador-monedas
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` tiene las versiones exactas (entre otras `mo-gymnasium==1.3.2`, `gymnasium==1.4.0`, `numpy==2.4.6`, `pygame==2.6.1`, `matplotlib==3.11.2`, `plotly==7.2.0`, `PyYAML==6.0.4`, `tqdm==4.70.1`).

### 2.2. Comandos de test, caso por caso

Todos los scripts se ejecutan **desde la raíz del repositorio, con el entorno activado y como módulos** (`python -m carpeta.script`). Los comandos de este apartado no escriben en `results/` ni en `models/` (`tests` solo hace entrenamientos cortos en memoria).

Test de un modelo guardado. Cada uno tarda ~4 s y abre una gráfica de la recompensa de cada partida; el script termina al cerrarla. Para verlo en una ventana, añade `human 1` al final (~15 s). El valor de cada línea es la recompensa esperada.

```bash
# Nivel 1 (base.yaml): monedas fijas, sin umbral. Esperado: 16,0
python -m scripts.evaluacion_scripts.buscador_test

# Nivel 2 (nivel2.yaml): umbral de 5 puntos y límite de 50 pasos. Esperado: 15,0
python -m scripts.evaluacion_scripts.buscador_test configs/nivel2.yaml

# Caso 1, Base (experimento final: sin lava mortal, sin penalización)
python -m scripts.evaluacion_scripts.buscador_test configs/final.yaml qlearning 10        # 18,0
python -m scripts.evaluacion_scripts.buscador_test configs/final.yaml sarsa 10            # 18,0
python -m scripts.evaluacion_scripts.buscador_test configs/final.yaml expected_sarsa 10   # 19,0

# Caso 2, solo lava mortal
python -m scripts.evaluacion_scripts.buscador_test configs/lava.yaml qlearning 10         # 15,0
python -m scripts.evaluacion_scripts.buscador_test configs/lava.yaml sarsa 10             # 16,0
python -m scripts.evaluacion_scripts.buscador_test configs/lava.yaml expected_sarsa 10    # 15,0

# Caso 3, solo penalización (−0,25 por paso)
python -m scripts.evaluacion_scripts.buscador_test configs/penalizacion_test.yaml qlearning 10        # 6,0
python -m scripts.evaluacion_scripts.buscador_test configs/penalizacion_test.yaml sarsa 10            # 6,0
python -m scripts.evaluacion_scripts.buscador_test configs/penalizacion_test.yaml expected_sarsa 10   # 6,0

# Caso 4, ambas (lava mortal + penalización −0,25)
python -m scripts.evaluacion_scripts.buscador_test configs/lava_penalizacion.yaml qlearning 10        # 6,5
python -m scripts.evaluacion_scripts.buscador_test configs/lava_penalizacion.yaml sarsa 10            # 6,5
python -m scripts.evaluacion_scripts.buscador_test configs/lava_penalizacion.yaml expected_sarsa 10   # 6,0
```

Tests del código y del entorno (no dependen de ningún caso):

```bash
python -m scripts.comprobar_scripts.tests                       # ~5 s. Termina con: TODOS LOS TESTS OK
python -m scripts.comprobar_scripts.comprobar_reproducibilidad  # ~10 s. Termina con: REPRODUCIBILIDAD OK
python -m entorno.buscador_env                                  # ~4 s. 12 líneas «OK» (incluye lava y penalización)
```

Jugar tú mismo con el teclado (teclas en el apartado 4):

```bash
python -m scripts.comprobar_scripts.buscador_test_human configs/nivel2.yaml             # nivel 2
python -m scripts.comprobar_scripts.buscador_test_human configs/lava_humano.yaml        # solo lava
python -m scripts.comprobar_scripts.buscador_test_human configs/lava_penalizacion.yaml  # ambas
```

Más detalles de las comprobaciones en el apartado 9.

### 2.3. Guía rápida: qué comando para cada situación

Con el entorno activado y desde la raíz. Los que entrenan cambian `models/` y `results/`: hazlo en una **copia** del repositorio (apartado 6, «Antes de reentrenar»).

| Quiero… | Comando | ¿Cambia models/ o results/? |
|---|---|---|
| Instalar | Opción A u opción B del apartado 2.1 | No |
| Comprobar que todo funciona (< 1 min) | `python -m scripts.comprobar_scripts.tests`<br>`python -m scripts.comprobar_scripts.comprobar_reproducibilidad` | No |
| Ver un agente jugando (demo, ~15 s) | `python -m scripts.evaluacion_scripts.buscador_test configs/final.yaml qlearning 10 human 1` | No |
| Jugar yo | `python -m scripts.comprobar_scripts.buscador_test_human configs/nivel2.yaml` | No |
| Probar un modelo concreto (~4 s) | `python -m scripts.evaluacion_scripts.buscador_test configs/lava.yaml sarsa 13`<br>(YAML del caso, agente `qlearning`, `sarsa` o `expected_sarsa` y semilla 10–19) | No |
| Regenerar las tablas y figuras de la memoria (~2–3 min) | Pasos F, G y H del apartado 6, en ese orden | No |
| Reentrenar un solo agente (~15 s) | `python -m scripts.entrenar_scripts.buscador_train configs/nivel2.yaml`<br>(cierra la gráfica al acabar) | **Sí** |
| Reproducir el experimento final (~9 min) | `python -m scripts.entrenar_scripts.buscador_final configs/final.yaml`<br>No empieza si ya existen los modelos: bórralos antes en la copia. | **Sí** |
| Repetir un barrido de hiperparámetros (~17–30 min cada uno) | `python -m scripts.entrenar_scripts.buscador_train_opt configs/fino_qlearning.yaml`<br>(los 6 YAML, en el paso B del apartado 6) | **Sí** |

### 2.4. Si algo falla

| Problema | Solución |
|---|---|
| `conda activate` falla en PowerShell. | Usa **Anaconda Prompt**. O, sin activar, lanza cada comando con `conda run -n buscador --no-capture-output python -m <modulo> [argumentos]`. |
| `No module named 'entorno'` (o `'agentes'`, `'libAI'`, `'scripts'`). | Ejecuta desde la **raíz** del repositorio (la carpeta `buscador-monedas`) y **como módulo**: `python -m scripts.evaluacion_scripts.buscador_test`, no `python scripts/evaluacion_scripts/buscador_test.py`. |
| Versión de Python incorrecta (por ejemplo, `pip install -r requirements.txt` falla). | Solo se ha probado con **Python 3.11** (3.11.18). Crea el entorno con `conda create -n buscador python=3.11` o `py -3.11 -m venv .venv`, actívalo e instala de nuevo. |
| La ventana de pygame no se abre o se cierra. | Con `conda run`, añade `--no-capture-output` (en el modo humano hace falta). La ventana de `buscador_test ... human 1` se cierra sola al acabar la partida: para ver más, sube el último número (partidas). En el modo humano, `Esc` o cerrar la ventana sale del juego. |
| Un script de entrenamiento no empieza porque ya existen modelos. | Es a propósito: `buscador_final`, `buscador_lava` y `buscador_penalizacion` no sobrescriben (tampoco `diagnostico_semillas` si existe su JSON). Trabaja en una **copia** y borra ahí sus `.pkl` y sus `train_*.json` (apartado 6, «Antes de reentrenar»). |

---

## 3. Requisitos y hardware

- **No hace falta GPU.** Todo es tabular y corre en CPU.
- **Equipo usado** (guardado en `results/hardware_final.json`): Intel Core Ultra 7 258V (8 núcleos lógicos), 31,4 GB de RAM, Windows 11, Python 3.11.18.
- **Tiempo de un entrenamiento de 20 000 episodios** (experimento final, media de 10 semillas, solo entrenamiento; sacado de `tiempo_train_s` de los JSON):

| Método | Media | Mínimo – máximo |
|---|---|---|
| Q-learning | 20,6 s | 13,7 – 37,4 s |
| SARSA | 12,1 s | 10,7 – 15,5 s |
| Expected SARSA | 21,0 s | 18,7 – 24,3 s |

Con penalización por paso o lava mortal el tiempo cambia (entre unos 8 y 61 s de media). Tarda más cuando el agente juega muchas partidas de 50 pasos sin llegar a la meta.

---

## 4. Ver al agente en acción

Todos estos comandos usan modelos ya incluidos. No hace falta entrenar.

**Agente entrenado en una ventana** (`buscador_test.py` con `human`). Argumentos: `[config] [agente] [semilla] [human] [partidas]`. La ventana dibuja el mapa entero y mueve al agente a 4 pasos por segundo. Al acabar, la consola da la recompensa media. Con `human` no se abre la gráfica de matplotlib.

| Comando | Qué se ve | Recompensa esperada |
|---|---|---|
| `python -m scripts.evaluacion_scripts.buscador_test configs/final.yaml qlearning 10 human 1` | Caso 1, Base (experimento final). Q-learning llega a la meta con 8 puntos en 46 pasos. | 18,0 |
| `python -m scripts.evaluacion_scripts.buscador_test configs/final.yaml sarsa 10 human 1` | Caso 1, Base. SARSA: 8 puntos en 46 pasos. | 18,0 |
| `python -m scripts.evaluacion_scripts.buscador_test configs/final.yaml expected_sarsa 10 human 1` | Caso 1, Base. Expected SARSA alcanza el máximo: 9 puntos en el paso 50. | 19,0 |
| `python -m scripts.evaluacion_scripts.buscador_test configs/lava.yaml sarsa 10 human 1` | Caso 2, Lava mortal. | 16,0 |
| `python -m scripts.evaluacion_scripts.buscador_test configs/penalizacion_test.yaml qlearning 10 human 1` | Caso 3, Penalización: −0,25 por paso, sin lava mortal. | 6,0 |
| `python -m scripts.evaluacion_scripts.buscador_test configs/lava_penalizacion.yaml qlearning 10 human 1` | Caso 4, Ambas: lava mortal y penalización −0,25. | 6,5 |

Las recompensas son las del test voraz guardado en el JSON de cada modelo (`mean_reward`). Se han comprobado ejecutando el comando sin `human`. Con `configs/final.yaml` hay que dar siempre el agente y la semilla, porque ese YAML no tiene `agente` ni `semilla`.

**Jugar tú** (modo humano, `buscador_test_human.py`). Usa las mismas reglas y el mismo wrapper que el agente. No necesita modelos.

```bash
python -m scripts.comprobar_scripts.buscador_test_human configs/nivel2.yaml
python -m scripts.comprobar_scripts.buscador_test_human configs/lava_humano.yaml
python -m scripts.comprobar_scripts.buscador_test_human configs/lava_penalizacion.yaml
```

Sin argumento usa `configs/base.yaml` (nivel 1). El YAML debe tener una clave `semilla`. Por eso `final.yaml`, `lava.yaml`, `penalizacion.yaml` y `generalizacion.yaml` no sirven aquí; para jugar con lava mortal está `lava_humano.yaml`.

| Tecla | Acción |
|---|---|
| ← | izquierda (0) |
| ↑ | arriba (1) |
| → | derecha (2) |
| ↓ | abajo (3) |
| R | reiniciar la partida |
| Esc (o cerrar la ventana) | salir |

Un movimiento por pulsación: mantener la tecla pulsada no repite. La consola muestra las reglas del nivel y, en cada paso, la recompensa y los puntos. Al acabar, cómo termina la partida (meta con o sin umbral, lava o límite de pasos), la recompensa total, los puntos y los pasos. Después la partida se reinicia sola.

**Ruta escrita a mano** (prueba del dibujo):

```bash
python -m entorno.render
```

Abre la ventana y dibuja la ruta a mano de la comprobación de cordura: 47 pasos a 4 por segundo (unos 12 s), recompensa 13,0 y 3 puntos (nivel 1).

---

## 5. Estructura del repositorio

```
buscador-monedas/
├── README.md                     este archivo
├── requirements.txt              paquetes con versiones exactas (Python 3.11.18)
├── .gitignore                    archivos que no se suben
├── configs/                      un YAML por experimento (ver apartado 8)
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
├── libAI/                        código del profesor, copiado sin modificar
│   ├── __init__.py
│   ├── epsilon_greedy.py         EpsilonGreedyGeom y otras ε-greedy
│   └── results.py                clase Results de clase (no la usa este proyecto)
├── scripts/
│   ├── entrenar_scripts/         entrenamientos y barridos (6 scripts)
│   ├── evaluacion_scripts/       test, búsqueda exacta, generalización y exploración (7)
│   ├── figuras_scripts/          análisis, tablas y figuras (13)
│   └── comprobar_scripts/        tests, reproducibilidad y modo humano (3)
├── models/                       tablas Q entrenadas (.pkl)
│   ├── qtable_<agente>_nivel2_semilla<10-19>.pkl    caso 1: experimento final (30)
│   ├── qtable_qlearning_nivel<1|2>_semilla0.pkl      pruebas de configs/base.yaml y nivel2.yaml
│   ├── lava/                     caso 2: lava mortal (30)
│   ├── penalizacion/paso_<p>/    estudio de penalización: −0,05, −0,1, −0,25, −0,5 (4 × 30)
│   └── lava_penalizacion/        caso 4: lava mortal + penalización −0,25 (30)
├── results/                      resultados en bruto (.json) y tablas (.md, .csv)
│   ├── train_*.json, barrido_*.json, analisis_*.json, tabla_*.md|csv, ...
│   ├── lava/
│   ├── penalizacion/paso_<p>/
│   └── lava_penalizacion/
├── figuras/                      figuras para la memoria (.png)
└── memoria/                      memoria.pdf
```

Los «casos» son las cuatro combinaciones de lava mortal (sí/no) y penalización por paso (0 o −0,25). La memoria los llama así:

| Caso | Nombre en la memoria | Lava mortal | Penalización por paso | Modelos |
|---|---|---|---|---|
| 1 | Base | No | 0 | `models/` (experimento final) |
| 2 | Lava mortal | Sí | 0 | `models/lava/` |
| 3 | Penalización | No | −0,25 | `models/penalizacion/paso_-0.25/` |
| 4 | Ambas | Sí | −0,25 | `models/lava_penalizacion/` |

**Scripts** (todos con `python -m scripts.<carpeta>.<script>`; entre corchetes, los argumentos opcionales y su valor por defecto):

| Script | Qué hace | Qué genera |
|---|---|---|
| **entrenar_scripts/** | | |
| `buscador_train [configs/base.yaml]` | Entrena un agente con el YAML; hace el test voraz y el de los dos baselines. Abre una gráfica de curvas. | `models/[subcarpeta/]qtable_<agente>_nivel<n>_semilla<s>.pkl` y `results/[subcarpeta/]train_<agente>_nivel<n>_semilla<s>_<fecha>.json` |
| `buscador_train_opt [configs/nivel2.yaml]` | Barrido α–γ: un agente nuevo por (α, γ, semilla) y test voraz. Abre el mapa de calor. | `results/barrido_<agente>_nivel2[_fino]_<fecha>.json` y `figuras/barrido_<agente>_nivel2[_fino].png` |
| `buscador_final [configs/final.yaml]` | Experimento final: 3 métodos × 10 semillas. **No empieza si ya existe algún modelo** o `hardware_final.json`. | 30 modelos en `models/`, 30 `results/train_*.json` y `results/hardware_final.json` |
| `buscador_lava [configs/lava.yaml]` | Igual, con lava mortal. Comprueba que el resto de la configuración es igual que `final.yaml`. No sobrescribe. | `models/lava/` y `results/lava/` (30 + 30) |
| `buscador_penalizacion [configs/penalizacion.yaml]` | Igual, con cada penalización por paso (−0,05, −0,1, −0,25, −0,5). No sobrescribe. | `models/penalizacion/paso_<p>/` y `results/penalizacion/paso_<p>/` (120 + 120) |
| `entrenar_demo [configs/lava_penalizacion.yaml]` | Caso 4: lava mortal + penalización −0,25, 3 métodos × 10 semillas. **No comprueba si ya existen**: sobrescribe los `.pkl`. | `models/lava_penalizacion/` y `results/lava_penalizacion/` (30 + 30) |
| **evaluacion_scripts/** | | |
| `buscador_test [config] [agente] [semilla] [human] [partidas]` | Carga un modelo y hace el test voraz (ε = 0). Por defecto, `configs/base.yaml` y las partidas del YAML (100). | Solo consola (y gráfica si no es `human`) |
| `optimo_exacto` | Búsqueda exacta (BFS) del máximo del nivel 2: **19**. Valida la BFS con el entorno real (26 096 transiciones). | `results/optimo_exacto.json` |
| `estados_visitados` | Cuenta los estados visitados por los 30 modelos del experimento final (frente a 6893 alcanzables en 50 pasos). | `results/estados_visitados.json` |
| `mapas_variantes [configs/generalizacion.yaml]` | Genera y valida los 11 mapas de la prueba de generalización (control + familia A + familia B). | `results/mapas_variantes.json` |
| `buscador_generalizacion [configs/generalizacion.yaml]` | Juega los 30 modelos finales y los baselines en los 11 mapas, sin reentrenar. Necesita `mapas_variantes.json`. | `results/generalizacion.json` y `results/tabla_generalizacion.md` |
| `analisis_exploracion` | Juega los 120 modelos de los 4 casos con ε = 0, 0,01, 0,05, 0,10, 0,15 y 0,20 en el test (100 partidas). Comprueba que no cambia ningún modelo. | `results/analisis_exploracion.json` y `results/tabla_exploracion.md` |
| `diagnostico_semillas` | Diagnóstico de dos ejecuciones raras de Expected SARSA (semilla 16 sin lava; semilla 12 con lava). **No hace nada si ya existe su JSON.** | `results/diagnostico_semillas.json` |
| **figuras_scripts/** | | |
| `analisis_final` | Tabla del experimento final (métodos y baselines). | `results/analisis_final.json`, `results/tabla_final.md` y `.csv` |
| `analisis_lava` | Tabla del caso 2 (muertes en lava, victorias, comparación entre métodos). | `results/analisis_lava.json`, `results/tabla_lava.md` y `.csv` |
| `analisis_penalizacion` | Tabla del estudio de penalización (5 valores, incluido el 0). | `results/analisis_penalizacion.json`, `results/tabla_penalizacion.md` y `.csv` |
| `analisis_casos` | Comparación de los 4 casos. | `results/analisis_casos.json` y `results/tabla_casos.md` |
| `plot_mapa` | Dibuja el mapa del juego leído de `entorno/mapa.py` (lava, suelo, inicio, meta y monedas con su valor). | `figuras/mapa_juego.png` |
| `plot_final` | Curvas de aprendizaje con los baselines y tasa de éxito del experimento final. | `figuras/curvas_final.png` y `figuras/tasa_exito_final.png` |
| `plot_lava` | Muertes en lava durante el entrenamiento. | `figuras/lava_muertes.png` |
| `plot_penalizacion` | Victorias y pasos frente a la penalización, y rutas con −0,5. Necesita `analisis_penalizacion.json`. | `figuras/penalizacion_resumen.png` y `figuras/penalizacion_rutas.png` |
| `plot_exploracion` | Victorias frente a ε en el test. Necesita `analisis_exploracion.json`. | `figuras/exploracion_victorias.png` |
| `plot_rutas_final` | Rutas voraces de los tres métodos (experimento final, semilla 10). | `figuras/rutas_final.png` |
| `plot_policy [qlearning] [2]` | Juega **una partida** voraz y **dibuja la ruta** sobre el mapa (flecha numerada por paso; «x» si choca). **No es un mapa de política**: no muestra la mejor acción de cada casilla. Usa el modelo de semilla 0 de `base.yaml` (nivel 1) o `nivel2.yaml` (nivel 2): solo existen los de Q-learning. | `figuras/ruta_<agente>_nivel<n>.png` |
| `plot_politica_v` | **Mapa de la política** voraz (flecha de la mejor acción en cada casilla, con las banderas a cero: ninguna moneda cogida) y de V(s): en cada casilla, el máximo de maxₐ Q(s, a) entre todas las combinaciones de monedas visitadas. Tres métodos, nivel 2, semilla 10. | `figuras/politica_v.png` |
| `plot_results_html` | Tabla HTML con la configuración y el test de cada `results/train_*.json` (los 30 del experimento final), curvas de entrenamiento con los baselines y ε (plotly). | `results/buscador_train.html` (unos 23 MB; no se incluye en el repositorio) |
| **comprobar_scripts/** | | |
| `tests` | Tests con `assert`: entorno, actualizaciones calculadas a mano y reproducibilidad. | Solo consola |
| `comprobar_reproducibilidad` | Repite el test de los 30 modelos finales, el máximo exacto y la validación cruzada. | Solo consola |
| `buscador_test_human [configs/base.yaml]` | Modo humano con el teclado. | Solo ventana y consola |

Además, cuatro módulos tienen su propia prueba: `python -m entorno.buscador_env`, `python -m entorno.render`, `python -m agentes.aleatorio` y `python -m agentes.heuristico` (apartados 4 y 9).

---

## 6. Experimentos y cómo reproducirlos

### Protocolo

- **Entorno de los experimentos:** nivel 2, umbral 5, límite de 50 pasos, `penalizacion_paso: 0` (salvo en las variantes).
- **Criterio de parada fijado de antemano:** **20 000 episodios** de entrenamiento en todos los métodos.
- **Evaluación:** separada del entrenamiento y **voraz** (ε = 0), 100 partidas. En los niveles 1 y 2 el entorno es determinista, así que las 100 partidas voraces dan lo mismo; se mantienen 100 para usar el mismo protocolo en todos los casos.
- **Semillas fijas:** `random.seed`, `np.random.seed`, `env.action_space.seed` y `env.reset(seed=...)` (apartado 7).
- **Mismas condiciones** para los tres métodos (mismo entorno, episodios, rejilla y semillas).

**Barrido de hiperparámetros** (`buscador_train_opt.py`, como `taxi_q_learning_train_opt.py` de la práctica 6). Para cada (α, γ) y cada semilla se entrena un agente nuevo y se evalúa en voraz. El mapa de calor muestra la media de las semillas.

| Barrido | α | γ | Semillas | Ejecuciones por método | YAML |
|---|---|---|---|---|---|
| Grueso | 0,1 · 0,3 · 0,5 · 0,7 · 0,9 | 0,5 · 0,7 · 0,9 · 0,95 · 0,99 | 0, 1, 2 | 75 | `configs/nivel2.yaml`, `configs/nivel2_sarsa.yaml`, `configs/nivel2_expected_sarsa.yaml` |
| Fino | 0,02 · 0,05 · 0,1 · 0,2 · 0,3 | 0,9 · 0,95 · 0,97 · 0,99 · 0,995 | 0, 1, 2, 3, 4 | 125 | `configs/fino_qlearning.yaml`, `configs/fino_sarsa.yaml`, `configs/fino_expected_sarsa.yaml` |

El barrido fino se amplía hacia α bajo porque, en el grueso, el mejor α de Q-learning y de SARSA fue 0,1, el borde de la rejilla.

- **Hiperparámetros finales de cada método** (elegidos con el barrido fino; están en `configs/final.yaml`): Q-learning α = 0,05, γ = 0,97; SARSA α = 0,02, γ = 0,99; Expected SARSA α = 0,02, γ = 0,90.
- **Semillas de la comparación final:** 10 a 19 (10 semillas por método).

### Antes de reentrenar

> **Aviso.** Los resultados y modelos del repositorio son los de la memoria. Volver a entrenar **cambia `results/` y `models/`**. Hazlo en una **copia** del repositorio.
>
> - `buscador_train` sobrescribe el `.pkl` (mismo nombre) y añade un JSON nuevo con otra fecha.
> - `buscador_train_opt` añade un JSON nuevo y sobrescribe el PNG del barrido.
> - `buscador_final`, `buscador_lava` y `buscador_penalizacion` **no empiezan** si ya existen sus modelos. Para repetirlos, borra antes (en la copia) sus `.pkl` y sus `train_*.json`.
> - `entrenar_demo` **sí sobrescribe** los `.pkl` sin avisar. Además deja dos JSON por semilla, y los análisis esperan uno solo (`analisis_casos`, `comprobar_reproducibilidad`, etc. se paran). Borra antes los JSON viejos.
> - Los scripts de análisis y figuras (pasos E–H) **no entrenan**: usan los JSON y modelos guardados. Sobrescriben sus tablas y figuras, pero con el mismo contenido. Comprobado: las tablas regeneradas son idénticas byte a byte; en la generalización solo cambia el tiempo de ejecución.

Los tiempos de A–D son la suma de los tiempos guardados en los JSON (en los barridos, entrenamiento + test; en el resto, solo entrenamiento). Los de E–H están medidos al ejecutar los comandos.

### Receta (en el orden de la memoria)

**A) Referencias: agente aleatorio y heurístico.** Unos segundos. No reentrena.

```bash
python -m agentes.aleatorio
python -m agentes.heuristico
```

100 partidas en nivel 1 y nivel 2 (semilla 0). En nivel 2: aleatorio −9,15 de media; heurístico −15,0 (24 pasos, pisa las dos envenenadas). Las cifras de la tabla final (1000 partidas, semillas 10–19) salen del paso C: `buscador_train` juega los dos baselines con la misma semilla que cada agente y las guarda en su JSON.

*En la memoria:* filas Aleatorio y Heurístico de la Tabla 1 y sus dos líneas en la Figura 2 (apartado 5.1).

**B) Barridos de hiperparámetros** (grueso y fino). Entrena. Genera `results/barrido_*.json` y `figuras/barrido_*_nivel2[_fino].png` (mapas de calor).

```bash
python -m scripts.entrenar_scripts.buscador_train_opt configs/nivel2.yaml
python -m scripts.entrenar_scripts.buscador_train_opt configs/nivel2_sarsa.yaml
python -m scripts.entrenar_scripts.buscador_train_opt configs/nivel2_expected_sarsa.yaml
python -m scripts.entrenar_scripts.buscador_train_opt configs/fino_qlearning.yaml
python -m scripts.entrenar_scripts.buscador_train_opt configs/fino_sarsa.yaml
python -m scripts.entrenar_scripts.buscador_train_opt configs/fino_expected_sarsa.yaml
```

| YAML | Semillas | Ejecuciones | Tiempo |
|---|---|---|---|
| `nivel2.yaml` (Q-learning, grueso) | 0–2 | 75 | ~18 min |
| `nivel2_sarsa.yaml` | 0–2 | 75 | ~17 min |
| `nivel2_expected_sarsa.yaml` | 0–2 | 75 | ~24 min |
| `fino_qlearning.yaml` | 0–4 | 125 | ~25 min |
| `fino_sarsa.yaml` | 0–4 | 125 | ~21 min |
| `fino_expected_sarsa.yaml` | 0–4 | 125 | ~30 min |

Al final se abre el mapa de calor; el script termina al cerrarlo (el JSON y el PNG ya están guardados).

*En la memoria:* apartado 4 (diseño y barridos) y Anexo A (Figura 6).

**C) Experimento final** (30 modelos: 3 métodos × semillas 10–19). Entrena. ~9 min.

```bash
python -m scripts.entrenar_scripts.buscador_final configs/final.yaml
```

Genera los 30 modelos de `models/`, los 30 `results/train_*_nivel2_semilla1*_*.json` y `results/hardware_final.json`. De ahí salen la tabla final, las curvas y las rutas (paso H).

*En la memoria:* apartado 5.1, Tabla 1, Figuras 2 a 4 y Anexo B.

Resultado (como la Tabla 1 de la memoria; datos de `results/tabla_final.md` y de los JSON de entrenamiento):

| Método | Hiperparámetros | Test voraz (media ± desv.) | Test mín / máx | Partidas ganadas en test | Victorias en entrenamiento (ep. 15 001–20 000) | Episodios hasta el 80 % (media ± desv.) | Tiempo medio train |
|---|---|---|---|---|---|---|---|
| Aleatorio | — | −9,31 ± 1,68 | −15 / −6 | 0,0 % | — | — | — |
| Heurístico | — | −15,00 ± 0,00 | −15 / −15 | 0,0 % | — | — | — |
| Q-learning | α = 0,05, γ = 0,97 | 16,50 ± 0,85 | 16 / 18 | 100,0 % | 0,918 | 5165 ± 2708 (10/10) | 20,6 s |
| SARSA | α = 0,02, γ = 0,99 | 16,60 ± 0,97 | 16 / 18 | 100,0 % | 0,989 | 3937 ± 1420 (10/10) | 12,1 s |
| Expected SARSA | α = 0,02, γ = 0,90 | 14,80 ± 6,03 | −2 / 19 | 90,0 % | 0,832 | 3952 ± 1653 (9/10) | 21,0 s |

- **Test voraz:** media ± desviación (ddof = 1) de la media de cada una de las 10 semillas. En los baselines, de las 1000 partidas.
- **Episodios hasta el 80 %:** primer episodio en que la tasa de victorias de los últimos 100 episodios llega al 80 %. Este umbral de rendimiento se fijó **antes** del experimento final. Media ± desviación (ddof = 1) entre las semillas que lo alcanzan; entre paréntesis, cuántas son (n/10). La mediana y el mínimo–máximo están en `tabla_final.md`.
- **Victorias en entrenamiento:** proporción de episodios ganados entre el 15 001 y el 20 000 (con exploración), media de las 10 semillas.

**D) Variantes de recompensa.** Mismos α, γ, episodios y semillas (10–19) que el paso C. Entrenan.

```bash
python -m scripts.entrenar_scripts.buscador_lava configs/lava.yaml                  # caso 2, ~5 min
python -m scripts.entrenar_scripts.buscador_penalizacion configs/penalizacion.yaml  # 4 penalizaciones, ~50 min
python -m scripts.entrenar_scripts.entrenar_demo configs/lava_penalizacion.yaml     # caso 4, ~7 min
```

- Lava mortal (caso 2): 30 ejecuciones en `models/lava/` y `results/lava/`. *En la memoria:* apartado 5.2.1 (ni `tabla_lava` ni `lava_muertes.png` aparecen en ella).
- Penalización por paso −0,05, −0,1, −0,25 y −0,5: 120 ejecuciones en `penalizacion/paso_<p>/`. La de −0,25 es el caso 3 (Penalización). La penalización 0 es el experimento final. Por penalización: ~9, ~23, ~13 y ~6 min. *En la memoria:* apartado 5.2.2 y Anexo C (Figuras 7 y 8 y la tabla por valor de penalización).
- Lava mortal + penalización −0,25 (caso 4, Ambas): 30 ejecuciones en `lava_penalizacion/`.
- Los cuatro casos juntos (Base, Lava mortal, Penalización y Ambas) se comparan con `analisis_casos` (paso H). *En la memoria:* apartado 5.2.3 y Tabla 2.

**E) Test voraz** de un modelo guardado. Unos 4 s. No reentrena. No aparece en la memoria: sirve para comprobar un modelo o hacer la demo.

```bash
python -m scripts.evaluacion_scripts.buscador_test configs/final.yaml qlearning 10
```

Cambia el YAML, el agente (`qlearning`, `sarsa`, `expected_sarsa`) y la semilla (10–19) para cualquier otro modelo. Sin `human` abre una gráfica de la recompensa de cada partida; el script termina al cerrarla. Recompensas esperadas: apartado 9.

**F) Generalización a 11 mapas.** No reentrena. Unos 25 s en total.

```bash
python -m scripts.evaluacion_scripts.mapas_variantes configs/generalizacion.yaml
python -m scripts.evaluacion_scripts.buscador_generalizacion configs/generalizacion.yaml
```

El primero genera y valida los mapas (semilla de mapas 0; misma lava, inicio y meta; solo cambian las monedas). El segundo juega en ellos los 30 modelos del paso C. Resultado: `results/tabla_generalizacion.md` y `results/generalizacion.json`.

*En la memoria:* apartado 5.3 y Tabla 3.

**G) Exploración en el test.** No reentrena. Unos 25 s.

```bash
python -m scripts.evaluacion_scripts.analisis_exploracion
```

Juega los 120 modelos de los 4 casos con ε = 0, 0,01, 0,05, 0,10, 0,15 y 0,20 (100 partidas por modelo y ε). Resultado: `results/tabla_exploracion.md` y `results/analisis_exploracion.json`. La figura sale con `plot_exploracion` (paso H).

*En la memoria:* apartado 5.4, Tabla 4 y Figura 5.

**H) Análisis, tablas y figuras.** No reentrenan. Cada uno tarda entre 4 y 10 s. El orden importa solo donde se indica.

```bash
python -m scripts.evaluacion_scripts.optimo_exacto          # máximo exacto = 19
python -m scripts.evaluacion_scripts.estados_visitados
python -m scripts.figuras_scripts.analisis_final            # Tabla 1 (5.1)
python -m scripts.figuras_scripts.analisis_lava             # tabla_lava: no aparece en la memoria
python -m scripts.figuras_scripts.analisis_penalizacion     # 5.2.2 y tabla del Anexo C; antes de plot_penalizacion
python -m scripts.figuras_scripts.analisis_casos            # Tabla 2 (5.2.3)
python -m scripts.figuras_scripts.plot_mapa                 # Figura 1 (apartado 2)
python -m scripts.figuras_scripts.plot_final                # Figuras 2 y 3 (5.1)
python -m scripts.figuras_scripts.plot_lava                 # no aparece en la memoria
python -m scripts.figuras_scripts.plot_penalizacion         # Figuras 7 y 8 (Anexo C)
python -m scripts.figuras_scripts.plot_exploracion          # Figura 5 (5.4); después del paso G
python -m scripts.figuras_scripts.plot_rutas_final          # Figura 4 (5.1)
python -m scripts.figuras_scripts.plot_politica_v           # Figura 9 (Anexo D)
```

**Figuras** (`figuras/`):

| Archivo | Qué muestra | Script | Memoria |
|---|---|---|---|
| `mapa_juego.png` | Mapa del juego (18 × 6): lava, suelo, inicio (I), meta (M) y monedas con su valor (oro +3, cobre +1, envenenada −5). | `plot_mapa` | Figura 1 (apartado 2) |
| `barrido_qlearning_nivel2.png` | Barrido grueso de Q-learning, nivel 2: mapa de calor de la recompensa media del test voraz para cada (α, γ), media de 3 semillas. | `buscador_train_opt` | Figura 6 (Anexo A) |
| `barrido_sarsa_nivel2.png` | Igual, para SARSA. | `buscador_train_opt` | Figura 6 (Anexo A) |
| `barrido_expected_sarsa_nivel2.png` | Igual, para Expected SARSA. | `buscador_train_opt` | Figura 6 (Anexo A) |
| `barrido_<agente>_nivel2_fino.png` | Barrido fino: igual, con la rejilla fina y 5 semillas (3 figuras). | `buscador_train_opt` | Figura 6 (Anexo A) |
| `curvas_final.png` | Curvas de aprendizaje del experimento final, con los baselines. | `plot_final` | Figura 2 (apartado 5.1) |
| `tasa_exito_final.png` | Tasa de éxito durante el entrenamiento. | `plot_final` | Figura 3 (apartado 5.1) |
| `rutas_final.png` | Ruta voraz de los tres métodos (semilla 10). | `plot_rutas_final` | Figura 4 (apartado 5.1) |
| `politica_v.png` | Mapa de la política voraz (banderas a cero) y de V(s) (máximo entre combinaciones de monedas) de los tres métodos (semilla 10). | `plot_politica_v` | Figura 9 (Anexo D) |
| `lava_muertes.png` | Muertes en lava durante el entrenamiento (caso 2, Lava mortal). | `plot_lava` | No aparece en la memoria |
| `penalizacion_resumen.png` | Victorias y pasos frente a la penalización por paso. | `plot_penalizacion` | Figura 7 (Anexo C) |
| `penalizacion_rutas.png` | Rutas voraces con penalización −0,5 (semilla 10). | `plot_penalizacion` | Figura 8 (Anexo C) |
| `exploracion_victorias.png` | Victorias frente a ε en el test, en los 4 casos. | `plot_exploracion` | Figura 5 (apartado 5.4) |

La Figura 6 (Anexo A) reúne los 6 mapas de calor de los barridos, grueso y fino.

**Tablas de la memoria:** Tabla 1 = `tabla_final` (5.1); Tabla 2 = `tabla_casos` (5.2.3); Tabla 3 = `tabla_generalizacion` (5.3); Tabla 4 = `tabla_exploracion` (5.4). La tabla por valor de penalización del Anexo C sale de `tabla_penalizacion`. `tabla_lava` no aparece en la memoria.

**Tablas** (`results/`): `tabla_final.md|csv`, `tabla_lava.md|csv`, `tabla_penalizacion.md|csv`, `tabla_casos.md`, `tabla_exploracion.md` y `tabla_generalizacion.md`. Las `.md` usan coma decimal y las `.csv`, punto.

---

## 7. Semillas

| Uso | Semillas | Dónde se fija |
|---|---|---|
| Barrido grueso | 0, 1, 2 | `barrido.semillas` de `configs/nivel2*.yaml` |
| Barrido fino | 0, 1, 2, 3, 4 | `barrido.semillas` de `configs/fino_*.yaml` |
| Experimento final y variantes (lava, penalización, lava + penalización) | 10 a 19 | `semillas` de `final.yaml`, `lava.yaml`, `penalizacion.yaml` y `lava_penalizacion.yaml` |
| Pruebas de `base.yaml` y `nivel2.yaml` | 0 | `semilla` del YAML |
| Test voraz | La del modelo | `buscador_test` usa la semilla del modelo para `env.reset`. Es determinista: las 100 partidas dan lo mismo. |
| Baselines en cada ejecución | La del agente | `test_referencia` de `buscador_train.py` |
| Generalización: mapas | 0, 1, 2, … (una por intento) | `mapas.semilla_mapas` de `generalizacion.yaml` |
| Generalización: modelos | 10 a 19 | `semillas` de `generalizacion.yaml` |
| Exploración en el test | 1000 · semilla del modelo + round(100 · ε) | `analisis_exploracion.py` |
| Tests de reproducibilidad | 0 (misma semilla dos veces), 1 y 2 (deben dar tablas distintas) | `tests.py` |
| Modo humano | `semilla` del YAML (p. ej. 10 en `lava_humano.yaml`) | `env.reset(seed=...)` |

**Qué se fija** en cada ejecución: `random.seed` (la ε-greedy de clase usa `random.uniform`), `np.random.seed`, `env.action_space.seed` (la exploración usa `action_space.sample()`) y `env.reset(seed=...)`.

**Lanzar una semilla concreta:**
- Test o demo: la semilla es el tercer argumento de `buscador_test` (por ejemplo, `configs/lava.yaml sarsa 13`).
- Entrenar una sola semilla: `buscador_train` con un YAML de una sola `semilla` (como `base.yaml` o `nivel2.yaml`). Cambia `semilla:` en el YAML, o copia el YAML y cambia la copia.
- Entrenar varias: cambia la lista `semillas` de `final.yaml` (o de la variante) en una copia del repositorio.

---

## 8. Qué incluye el repositorio

- **Modelos entrenados** (`models/`, unos 9 MB): las tablas Q de todos los casos. Permiten repetir el test, los análisis y las figuras sin volver a entrenar.
  - `models/`: 30 del experimento final + 2 de prueba (Q-learning, semilla 0, niveles 1 y 2).
  - `models/lava/` (30), `models/penalizacion/paso_<p>/` (4 × 30), `models/lava_penalizacion/` (30).
- **Resultados en bruto** (`results/`, unos 151 MB), con la misma estructura de carpetas. Cada `train_*.json` guarda la configuración completa (YAML + semilla) y los datos sin procesar: recompensas por episodio, tests intermedios, ε, cómo acaba cada episodio (victoria, puntos, pasos, lava), test voraz, baselines y tiempo. Cada `barrido_*.json` guarda α, γ, semilla, recompensas del test y tiempo de cada ejecución. También están los `analisis_*.json`, las tablas `.md`/`.csv`, `optimo_exacto.json`, `mapas_variantes.json`, `generalizacion.json`, `estados_visitados.json`, `diagnostico_semillas.json` y `hardware_final.json`.
- **Figuras** (`figuras/*.png`, unos 2 MB).
- **No se sube** `referencia_clase/` (código de clase solo para consultar), según `.gitignore`. Tampoco `results/buscador_train.html`, que se genera con `plot_results_html`.

**Qué YAML usa qué modelos:**

| YAML | Modelos que carga | ¿Funciona sin reentrenar? |
|---|---|---|
| `base.yaml` | `models/qtable_qlearning_nivel1_semilla0.pkl` | Sí, con `qlearning` (el agente por defecto) |
| `nivel2.yaml` | `models/qtable_qlearning_nivel2_semilla0.pkl` | Sí, con `qlearning` |
| `final.yaml` | `models/qtable_<agente>_nivel2_semilla<10-19>.pkl` | Sí (dar agente y semilla) |
| `generalizacion.yaml` | Los mismos 30 de `final.yaml` | Sí |
| `lava.yaml`, `lava_humano.yaml` | `models/lava/` | Sí |
| `penalizacion.yaml` | `models/penalizacion/paso_<p>/` | Sí (lo usan los scripts de entrenamiento y análisis) |
| `penalizacion_test.yaml` | `models/penalizacion/paso_-0.25/` | Sí (dar agente y semilla 10–19) |
| `lava_penalizacion.yaml` | `models/lava_penalizacion/` | Sí |
| `nivel2_sarsa.yaml`, `nivel2_expected_sarsa.yaml`, `fino_*.yaml` | Ninguno: solo sirven para los barridos, que no guardan modelos | Para `buscador_test` no: piden `qtable_<agente>_nivel2_semilla0.pkl`, que no existe |

---

## 9. Comprobaciones

Todas se han ejecutado en una copia del repositorio. Ninguna entrena (salvo los entrenamientos cortos de 200 episodios de `tests`).

**1. Tests** (~5 s):

```bash
python -m scripts.comprobar_scripts.tests
```

Salida esperada (al final):

```
A) Entorno OK
B) Actualizaciones a mano OK
C) Reproducibilidad OK: QLearning | ...
C) Reproducibilidad OK: SARSA | ...
C) Reproducibilidad OK: ExpectedSARSA | ...
TODOS LOS TESTS OK
```

**2. Reproducibilidad** (~10 s):

```bash
python -m scripts.comprobar_scripts.comprobar_reproducibilidad
```

```
1) Modelos que coinciden con su JSON: 30 de 30
2) Máximo exacto (BFS): 19.0
3) Validación cruzada: 6524 estados, 26096 transiciones, todas OK
REPRODUCIBILIDAD OK
```

**3. Comprobaciones de cordura del entorno** (~4 s). Recorre rutas escritas a mano y verifica con `assert` cada recompensa de la tabla del MDP: monedas, meta con y sin umbral, límite de 50 pasos, meta en el paso 50, penalización por paso y lava mortal. Después juega 1000 partidas aleatorias en nivel 1 y en nivel 2.

```bash
python -m entorno.buscador_env
```

Debe imprimir `Ruta a mano OK`, `Meta con umbral OK`, `Meta sin umbral OK`, `Límite de pasos OK`, `Meta en el paso 50 OK`, `Penalización por paso OK`, `Lava desde la salida OK`, `Lava tras una moneda OK`, `Borde no es lava OK`, `Ruta sin lava OK`, `Lava en el paso 50 OK` y `Lava con penalización OK`. En nivel 2, el aleatorio da −9,141 de media y no llega nunca a la meta.

**4. Test voraz de los modelos guardados** (~4 s cada uno; añade `human 1` para verlo en la ventana):

```bash
python -m scripts.evaluacion_scripts.buscador_test <config> <agente> 10
```

| Config | Q-learning | SARSA | Expected SARSA |
|---|---|---|---|
| `configs/final.yaml` (caso 1, Base) | 18,0 | 18,0 | 19,0 |
| `configs/lava.yaml` (caso 2, Lava mortal) | 15,0 | 16,0 | 15,0 |
| `configs/penalizacion_test.yaml` (caso 3, Penalización) | 6,0 | 6,0 | 6,0 |
| `configs/lava_penalizacion.yaml` (caso 4, Ambas) | 6,5 | 6,5 | 6,0 |

Todas con desviación 0 y semilla 10. Coinciden con `mean_reward` de su JSON. Además:
- `python -m scripts.evaluacion_scripts.buscador_test` (sin argumentos: `base.yaml`, nivel 1) → 16,0.
- `python -m scripts.evaluacion_scripts.buscador_test configs/nivel2.yaml` → 15,0.

**5. Demo corta por método** (ventana, una partida; recompensa esperada en el apartado 4):

```bash
python -m scripts.evaluacion_scripts.buscador_test configs/final.yaml qlearning 10 human 1
python -m scripts.evaluacion_scripts.buscador_test configs/final.yaml sarsa 10 human 1
python -m scripts.evaluacion_scripts.buscador_test configs/final.yaml expected_sarsa 10 human 1
```

**6. Modo humano:**

```bash
python -m scripts.comprobar_scripts.buscador_test_human configs/nivel2.yaml
```

Se abre la ventana y la consola muestra `Nivel 2 | Umbral: 5 puntos | Límite: 50 pasos | Penalización por paso: 0`. Cada flecha mueve una casilla.

---

## 10. Otros scripts de apoyo

No hacen falta para reproducir la memoria, pero se pueden usar:

- `buscador_test_human`: jugar a mano con las mismas reglas (apartado 4).
- `buscador_train`: entrenar un solo agente con un YAML de una semilla (`base.yaml`, `nivel2.yaml`). ~15 s.
- `plot_policy`: ruta voraz de un modelo de semilla 0 (solo Q-learning, niveles 1 y 2).
- `plot_results_html`: informe HTML interactivo de los 30 entrenamientos finales (`results/buscador_train.html`).
- `diagnostico_semillas`: diagnóstico de dos semillas raras de Expected SARSA. Solo escribe si no existe su JSON.
- `estados_visitados`: cuántos estados alcanzables llega a ver cada modelo final.
- `python -m entorno.render`: dibuja la ruta a mano en la ventana.
- `python -m agentes.aleatorio` y `python -m agentes.heuristico`: prueba rápida de los baselines.

---

## 11. La memoria

La memoria está en `memoria/memoria.pdf`. Se escribió en R Markdown; el código fuente de la memoria no se incluye.

---

## 12. Uso de IA

En este trabajo se ha usado IA generativa: Claude en el chat y Claude Code en la terminal. Las decisiones, la revisión del código y de los resultados, y la memoria son responsabilidad del autor. El detalle está en la sección «Declaración de uso de IA» de la memoria.

---

## 13. Referencias

1. Felten, F., Alegre, L. N., Nowé, A., Bazzan, A. L. C., Talbi, E. G., Danoy, G., y da Silva, B. C. (2023). A toolkit for reliable benchmarking and research in multi-objective reinforcement learning. *Advances in Neural Information Processing Systems, 36*. <https://papers.neurips.cc/paper_files/paper/2023/file/4aa8891583f07ae200ba07843954caeb-Paper-Datasets_and_Benchmarks.pdf>
2. Sutton, R. S., y Barto, A. G. (2018). *Reinforcement learning: An introduction* (2.ª ed.). MIT Press.
3. van Seijen, H., van Hasselt, H., Whiteson, S., y Wiering, M. (2009). A theoretical and empirical analysis of Expected Sarsa. En *2009 IEEE Symposium on Adaptive Dynamic Programming and Reinforcement Learning* (pp. 177–184). IEEE. <https://doi.org/10.1109/ADPRL.2009.4927542>
4. Watkins, C. J. C. H., y Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3–4), 279–292. <https://doi.org/10.1007/BF00992698>

**Material de las prácticas:** prácticas 6, 7A y 7B y Tema 6 de Introducción a la IA (UMH).
