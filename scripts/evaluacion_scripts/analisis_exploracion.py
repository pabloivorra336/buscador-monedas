import glob
import json
import os
import random
import sys
import time

import numpy as np

from libAI.epsilon_greedy import EpsilonGreedy
from scripts.entrenar_scripts.buscador_train import model_filename, AGENTES
from scripts.figuras_scripts.analisis_final import METODOS, NOMBRES, DDOF
from scripts.figuras_scripts.analisis_lava import proporcion_tramo, estadisticas, formato, lineas_tabla_md
from scripts.figuras_scripts.analisis_casos import CASOS, TOLERANCIA, cargar_caso, comprobar_iguales
from entorno.buscador_env import make_env

# Robustez con exploración en el test (criterios fijados antes de ver resultados).
# Juega los 120 modelos de analisis_casos.py con ε-greedy, sin reentrenar ni guardar modelos.

EPSILONS = [0, 0.01, 0.05, 0.10, 0.15, 0.20]
PARTIDAS = 100
# Medidas por modelo y ε: (clave, nombre en la tabla, solo con lava mortal)
MEDIDAS = [
    ("victorias", "Victorias", False),
    ("lava", "Muertes en lava", True),
    ("tiempo", "Tiempo agotado", False),
    ("puntos", "Puntos medios", False),
]
EPSILON_VERIFICACION = 0.01
SALIDA_JSON = os.path.join("results", "analisis_exploracion.json")
SALIDA_MD = os.path.join("results", "tabla_exploracion.md")


def semilla_partidas(semilla_modelo, epsilon):
    # una semilla por modelo y ε (el caso no entra)
    return 1000 * semilla_modelo + int(round(100 * epsilon))


def foto_archivos():
    # fecha de modificación y tamaño de los .pkl de models/ y de los archivos que ya hay en results/
    nombres = glob.glob(os.path.join("models", "**", "*.pkl"), recursive=True)
    nombres += [n for n in glob.glob(os.path.join("results", "**", "*"), recursive=True)
                if os.path.isfile(n) and n not in (SALIDA_JSON, SALIDA_MD)]
    foto = {}
    for nombre in nombres:
        st = os.stat(nombre)
        foto[nombre] = (st.st_mtime_ns, st.st_size)
    return foto


def jugar_partida_epsilon(agente, environment, epsilon_greedy, seed=None):
    """
    Como jugar_partida_lava (analisis_lava.py), pero eligiendo la acción como en train():
    con probabilidad ε una acción al azar (puede coincidir con la voraz) y si no la voraz.
    No actualiza la tabla Q.
    """
    state, info = environment.reset(seed=seed)
    state_d = agente.clave_estado(state)
    pasos = 0
    total_reward = 0
    while True:
        if epsilon_greedy.random_action():
            action = environment.action_space.sample()  # Explore
        else:
            action = int(np.argmax(agente.q_table[state_d]))  # Exploit
        next_state, reward, terminated, truncated, info = environment.step(action)
        total_reward += reward
        pasos += 1
        if terminated or truncated:
            break
        state_d = agente.clave_estado(next_state)
    return pasos, total_reward, info['puntos'], terminated, truncated, info['lava'], info['victoria']


def jugar_modelo(caso, metodo, d):
    # Juega las 100 partidas de cada ε con un modelo; devuelve una fila por ε
    config = d["config"]
    semilla = config["semilla"]
    environment = make_env(params=config["entorno"])
    agente = AGENTES[metodo](environment=environment, params=config["params"])
    agente.read_model(filename=model_filename(config))
    media_test = float(np.mean(d["rewards_test"]))
    filas = []
    for epsilon in EPSILONS:
        s = semilla_partidas(semilla, epsilon)
        random.seed(s)
        np.random.seed(s)
        environment.action_space.seed(s)
        epsilon_greedy = EpsilonGreedy(epsilon_max=epsilon, epsilon_min=epsilon,
                                       total_episodes=PARTIDAS, percentage_target=1.0)
        partidas = [jugar_partida_epsilon(agente, environment, epsilon_greedy, seed=s if i == 0 else None)
                    for i in range(PARTIDAS)]
        recompensas = np.array([p[1] for p in partidas], dtype=float)
        victorias = np.array([p[6] for p in partidas], dtype=bool)
        lava = np.array([p[5] for p in partidas], dtype=bool)
        tiempo = np.array([p[4] and not p[3] for p in partidas], dtype=bool)
        meta_sin_umbral = np.array([p[3] and not p[5] and not p[6] for p in partidas], dtype=bool)
        filas.append({
            "caso": caso[0], "metodo": metodo, "semilla": semilla, "epsilon": epsilon, "semilla_partidas": s,
            "victorias": float(np.mean(victorias)),
            "lava": float(np.mean(lava)),
            "tiempo": float(np.mean(tiempo)),
            "meta_sin_umbral": float(np.mean(meta_sin_umbral)),
            "puntos": float(np.mean([p[2] for p in partidas])),
            "pasos": float(np.mean([p[0] for p in partidas])),
            "recompensa": float(np.mean(recompensas)),
            "media_rewards_test": media_test,
            # control (solo con ε = 0): las 100 recompensas iguales a la media de rewards_test
            "control_ok": bool(np.all(np.abs(recompensas - media_test) <= TOLERANCIA)) if epsilon == 0 else None,
            "lava_y_victoria": int(np.sum(lava & victorias)),
            "suma_finales": float(np.mean(victorias) + np.mean(lava) + np.mean(tiempo) + np.mean(meta_sin_umbral)),
        })
    environment.close()
    return filas


def resumen(filas_modelo):
    # Media ± desviación (ddof = 1) y mínimo-máximo entre las 10 semillas de un caso, método y ε
    f0 = filas_modelo[0]
    lava_mortal = {c[0]: c[3] for c in CASOS}
    fila = {"caso": f0["caso"], "metodo": f0["metodo"], "epsilon": f0["epsilon"], "n_semillas": len(filas_modelo)}
    for clave, _, solo_lava in MEDIDAS:
        fila[clave] = None if solo_lava and not lava_mortal[f0["caso"]] \
            else estadisticas([f[clave] for f in filas_modelo])
    return fila


def celda(e, decimales):
    if e is None:
        return "no aplica"
    plantilla = "%." + str(decimales) + "f ± %." + str(decimales) + "f [%s-%s]"
    return plantilla % (e["media"], e["std"], formato(round(e["min"], decimales)), formato(round(e["max"], decimales)))


CABECERA = ["Caso", "Método", "ε", "Victorias", "Muertes en lava", "Tiempo agotado", "Puntos medios"]


def celdas(f):
    return ["%d" % f["caso"], NOMBRES[f["metodo"]], "%g" % f["epsilon"], celda(f["victorias"], 3),
            celda(f["lava"], 3), celda(f["tiempo"], 3), celda(f["puntos"], 2)]


def escribir_tabla_md(resumenes, verificacion, nombre):
    lineas = ["Tabla 1. Robustez con exploración en el test (media ± desviación [mín-máx] entre 10 semillas; "
              "proporciones sobre 100 partidas por semilla)", ""]
    lineas += lineas_tabla_md(CABECERA, [celdas(f) for f in resumenes])
    lineas += ["", "Tabla 2. Verificación descriptiva: muertes en lava con ε = %g frente al entrenamiento "
               "(episodios 15001-20000)" % EPSILON_VERIFICACION, ""]
    lineas += lineas_tabla_md(["Caso", "Método", "Test con ε = %g" % EPSILON_VERIFICACION,
                               "Entrenamiento 15001-20000"],
                              [["%d" % v["caso"], NOMBRES[v["metodo"]], celda(v["test"], 3),
                                celda(v["entrenamiento"], 3)] for v in verificacion])
    lineas += ["", "Notas:"]
    lineas += ["- Caso %d: %s (models/%s)." % (n, desc, sub.replace(os.sep, "/") + "/" if sub else "")
               for n, desc, sub, _, _ in CASOS]
    lineas += [
        "- 120 modelos (4 casos x 3 métodos x semillas 10-19), sin reentrenar. %d partidas por modelo y ε." % PARTIDAS,
        "- Acción: con probabilidad ε, action_space.sample() (puede ser la voraz: desvío real 0,75·ε); "
        "si no, argmax de la tabla Q. La tabla Q no se actualiza.",
        "- Semilla de las partidas: 1000·semilla del modelo + round(100·ε).",
        "- Control: con ε = 0 las 100 recompensas de cada modelo coinciden con la media de rewards_test de su JSON.",
        "- Desviación con ddof = %d. Sin comparaciones estadísticas." % DDOF,
    ]
    with open(nombre, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


if __name__ == "__main__":
    inicio = time.time()
    foto_antes = foto_archivos()
    todos = []
    for caso in CASOS:
        for metodo in METODOS:
            for nombre_json, d in cargar_caso(caso, metodo):
                todos.append((caso, metodo, nombre_json, d))
    comprobar_iguales(todos)
    print("Comprobación OK (analisis_casos.py): 4 casos x 3 métodos x 10 JSON, interruptores, subcarpetas, "
          "modelos presentes, mismos params por método y mismo entorno salvo los interruptores.")

    filas = []
    for caso, metodo, nombre_json, d in todos:
        filas += jugar_modelo(caso, metodo, d)

    # Control con ε = 0: si falla, se para
    fallos = [f for f in filas if f["epsilon"] == 0 and not f["control_ok"]]
    if fallos:
        print("ERROR: el control con ε = 0 falla en estos modelos:")
        for f in fallos:
            print(f["caso"], f["metodo"], f["semilla"], "| recompensa media:", f["recompensa"],
                  "| media rewards_test:", f["media_rewards_test"])
        sys.exit(1)
    print("Control OK: con ε = 0 las 100 partidas de los %d modelos dan la media de rewards_test de su JSON."
          % len([f for f in filas if f["epsilon"] == 0]))

    lava_mortal = {c[0]: c[3] for c in CASOS}
    otros = [f for f in filas if (f["lava"] > 0 and not lava_mortal[f["caso"]]) or f["lava_y_victoria"] > 0
             or abs(f["suma_finales"] - 1) > TOLERANCIA]
    if otros:
        print("ERROR: estas filas no pasan las comprobaciones (lava en casos 1/3, lava y victoria, suma de finales):")
        for f in otros:
            print(f)
        sys.exit(1)
    print("Comprobación OK: sin lava en los casos 1 y 3, ninguna partida es lava y victoria a la vez, "
          "y victorias + lava + tiempo + meta sin umbral = 1 en las %d filas." % len(filas))

    foto_despues = foto_archivos()
    cambiados = [n for n in foto_antes if foto_despues.get(n) != foto_antes[n]]
    if cambiados:
        print("ERROR: han cambiado archivos existentes:", cambiados)
        sys.exit(1)
    n_pkl = len([n for n in foto_antes if n.endswith(".pkl")])
    print("Comprobación OK: %d .pkl de models/ y %d archivos de results/ sin cambios (fecha y tamaño)."
          % (n_pkl, len(foto_antes) - n_pkl))

    resumenes = [resumen([f for f in filas if f["caso"] == caso[0] and f["metodo"] == metodo
                          and f["epsilon"] == epsilon])
                 for caso in CASOS for metodo in METODOS for epsilon in EPSILONS]

    # Verificación descriptiva: muertes con ε = 0.01 frente al entrenamiento (15001-20000), casos 2 y 4
    verificacion = []
    for caso in CASOS:
        if not caso[3]:
            continue
        for metodo in METODOS:
            test = [f["lava"] for f in filas if f["caso"] == caso[0] and f["metodo"] == metodo
                    and f["epsilon"] == EPSILON_VERIFICACION]
            entrenamiento = [proporcion_tramo(d["lava_train"], 15001, 20000) for c, m, _, d in todos
                             if c[0] == caso[0] and m == metodo]
            verificacion.append({"caso": caso[0], "metodo": metodo, "test": estadisticas(test),
                                 "entrenamiento": estadisticas(entrenamiento)})

    print("\nTabla 1. Media ± desv. [mín-máx] entre 10 semillas (ddof=%d); proporciones sobre %d partidas"
          % (DDOF, PARTIDAS))
    plantilla = "%-4s %-15s %-5s %-28s %-28s %-28s %s"
    print(plantilla % tuple(CABECERA))
    for f in resumenes:
        print(plantilla % tuple(celdas(f)))
    print("\nTabla 2. Muertes en lava: test con ε = %g frente al entrenamiento (episodios 15001-20000)"
          % EPSILON_VERIFICACION)
    for v in verificacion:
        print("Caso %d %-15s test: %-28s entrenamiento: %s" % (v["caso"], NOMBRES[v["metodo"]],
                                                              celda(v["test"], 3), celda(v["entrenamiento"], 3)))

    salida = {
        "criterios": {
            "epsilons": EPSILONS,
            "partidas_por_modelo_y_epsilon": PARTIDAS,
            "casos": [{"caso": n, "descripcion": desc, "models": os.path.join("models", sub),
                       "lava_mortal": lm, "penalizacion_paso": p} for n, desc, sub, lm, p in CASOS],
            "accion": "con probabilidad ε action_space.sample() (puede ser la voraz: desvío real 0,75·ε); "
                      "si no, argmax de la tabla Q; la tabla Q no se actualiza",
            "semilla": "1000·semilla_modelo + round(100·ε); random, np.random, action_space y primer reset",
            "control": "con ε = 0, |recompensa - media(rewards_test)| <= %g en las 100 partidas" % TOLERANCIA,
            "estadisticas": "media, desviación (ddof = %d), mínimo y máximo entre las 10 semillas" % DDOF,
            "verificacion": "muertes con ε = %g frente a lava_train en los episodios 15001-20000 (casos 2 y 4); "
                            "solo descriptiva" % EPSILON_VERIFICACION,
        },
        "resumen": resumenes,
        "verificacion": verificacion,
        "modelos": filas,
    }
    with open(SALIDA_JSON, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    escribir_tabla_md(resumenes, verificacion, SALIDA_MD)
    print("\nGuardado en", SALIDA_JSON, "y", SALIDA_MD)
    print("Tiempo: %.1f s" % (time.time() - inicio))
