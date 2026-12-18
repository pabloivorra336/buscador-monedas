import csv
import glob
import json
import os
import random
import sys

import numpy as np

from entorno.buscador_env import make_env
from scripts.entrenar_scripts.buscador_train import model_filename, AGENTES
from scripts.figuras_scripts.plot_policy import jugar_partida_voraz

# Análisis del estudio de penalización por paso (nivel 2, semillas 10 a 19).
# Para cada ejecución: carga el modelo, juega UNA partida voraz (ε = 0) en el entorno
# creado con la config guardada en su JSON y anota cómo acaba. No entrena ni dibuja nada.

PENALIZACIONES = [0, -0.05, -0.1, -0.25, -0.5]
METODOS = ["qlearning", "sarsa", "expected_sarsa"]
SEMILLAS = list(range(10, 20))
FINALES = ["meta_con_umbral", "meta_sin_umbral", "tiempo_agotado"]
TOLERANCIA = 1e-9      # para comparar recompensas con decimales (suma de -0.05, -0.1...)
NOMBRES = {"qlearning": "Q-learning", "sarsa": "SARSA", "expected_sarsa": "Expected SARSA"}


def carpeta_resultados(p):
    # Penalización 0: experimento final (results/); las demás: results/penalizacion/paso_<p>/
    if p == 0:
        return "results"
    return os.path.join("results", "penalizacion", "paso_" + str(p))


def cargar_json(p, metodo, semilla):
    # Debe haber exactamente un JSON por ejecución
    patron = os.path.join(carpeta_resultados(p),
                          "train_" + metodo + "_nivel2_semilla" + str(semilla) + "_*.json")
    nombres = glob.glob(patron)
    assert len(nombres) == 1, "Se esperaba un JSON y hay %d: %s" % (len(nombres), patron)
    with open(nombres[0], "r", encoding="utf-8") as f:
        return nombres[0], json.load(f)


def analizar_ejecucion(p, metodo, semilla):
    nombre_json, d = cargar_json(p, metodo, semilla)
    config = d["config"]
    # la config guardada debe ser la de esta ejecución
    assert config["agente"] == metodo and config["semilla"] == semilla
    assert config["entorno"]["penalizacion_paso"] == p
    # modelo: models/qtable_... (p = 0) o models/penalizacion/paso_<p>/qtable_... (subcarpeta del JSON)
    modelo = model_filename(config)
    seed = config["semilla"]
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params=config["entorno"])
    agente = AGENTES[metodo](environment=environment, params=config["params"])
    agente.read_model(filename=modelo)
    posiciones, acciones, total_reward, puntos, terminated = jugar_partida_voraz(agente, environment, seed)
    environment.close()

    # tipo de final: llegar a la meta (terminated) con o sin umbral, o agotar el tiempo
    if terminated and puntos >= config["entorno"]["umbral_puntos"]:
        final = "meta_con_umbral"
    elif terminated:
        final = "meta_sin_umbral"
    else:
        final = "tiempo_agotado"

    # COMPROBACIÓN: el test es determinista, así que la partida debe dar la media de rewards_test
    rewards_test = np.array(d["rewards_test"], dtype=float)
    media_test = float(np.mean(rewards_test))
    coincide = abs(total_reward - media_test) <= TOLERANCIA
    return {
        "penalizacion": p,
        "metodo": metodo,
        "semilla": semilla,
        "modelo": modelo,
        "json": nombre_json,
        "pasos": len(acciones),
        "puntos": float(puntos),
        "recompensa": float(total_reward),
        "final": final,
        "victoria": final == "meta_con_umbral",
        "media_rewards_test": media_test,
        "test_todas_iguales": bool(np.all(np.abs(rewards_test - rewards_test[0]) <= TOLERANCIA)),
        "coincide_con_test": bool(coincide),
    }


def resumen_grupo(ejecuciones):
    pasos = np.array([e["pasos"] for e in ejecuciones])
    puntos = np.array([e["puntos"] for e in ejecuciones])
    fila = {
        "penalizacion": ejecuciones[0]["penalizacion"],
        "metodo": ejecuciones[0]["metodo"],
        "n_semillas": len(ejecuciones),
        "victorias": int(sum(e["victoria"] for e in ejecuciones)),
        "pasos_mediana": float(np.median(pasos)),
        "pasos_min": int(np.min(pasos)),
        "pasos_max": int(np.max(pasos)),
        "puntos_mediana": float(np.median(puntos)),
        "puntos_min": float(np.min(puntos)),
        "puntos_max": float(np.max(puntos)),
    }
    for final in FINALES:
        fila[final] = int(sum(e["final"] == final for e in ejecuciones))
    return fila


def formato(x):
    # sin decimales si es entero (p. ej. 36 y no 36.0)
    return "%d" % x if float(x).is_integer() else "%g" % x


def celdas_texto(f):
    return [
        formato(f["penalizacion"]),
        NOMBRES[f["metodo"]],
        "%d/%d" % (f["victorias"], f["n_semillas"]),
        "%s [%d-%d]" % (formato(f["pasos_mediana"]), f["pasos_min"], f["pasos_max"]),
        "%s [%s-%s]" % (formato(f["puntos_mediana"]), formato(f["puntos_min"]), formato(f["puntos_max"])),
        "%d" % f["meta_con_umbral"],
        "%d" % f["meta_sin_umbral"],
        "%d" % f["tiempo_agotado"],
    ]


CABECERA = ["Penalización por paso", "Método", "Victorias", "Pasos: mediana [mín-máx]",
            "Puntos: mediana [mín-máx]", "Meta con umbral", "Meta sin umbral", "Tiempo agotado"]


def imprimir_tabla(filas):
    plantilla = "%-6s %-15s %-9s %-14s %-14s %-9s %-9s %-9s"
    cabecera = plantilla % ("Penal.", "Método", "Victorias", "Pasos med[mm]", "Puntos med[mm]",
                            "Meta+umb", "Meta-umb", "Tiempo")
    print(cabecera)
    print("-" * len(cabecera))
    for f in filas:
        print(plantilla % tuple(celdas_texto(f)))


def escribir_tabla_md(filas, nombre):
    lineas = ["| " + " | ".join(CABECERA) + " |",
              "|" + "---|" * len(CABECERA)]
    for f in filas:
        # Coma decimal (memoria en español); el guion del rango no se toca
        celdas = [c.replace(".", ",") for c in celdas_texto(f)]
        lineas.append("| " + " | ".join(celdas) + " |")
    lineas += [
        "",
        "Notas:",
        "- Nivel 2 (umbral de 5 puntos, límite de 50 pasos), semillas 10-19 (10 semillas por fila).",
        "- Una partida voraz (ε = 0) por semilla con el modelo entrenado y el entorno de su JSON; "
        "el test es determinista y su recompensa coincide con la media de rewards_test del JSON.",
        "- Victoria: llegar a la meta con puntos ≥ umbral. Las tres últimas columnas cuentan "
        "cuántas semillas acaban de cada forma.",
        "- Mediana, mínimo y máximo entre las 10 semillas.",
    ]
    with open(nombre, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


def escribir_tabla_csv(filas, nombre):
    # Números sin formatear, con punto decimal
    columnas = ["penalizacion", "metodo", "n_semillas", "victorias", "pasos_mediana", "pasos_min",
                "pasos_max", "puntos_mediana", "puntos_min", "puntos_max"] + FINALES
    with open(nombre, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columnas)
        for fila in filas:
            writer.writerow([fila[c] for c in columnas])


if __name__ == "__main__":
    ejecuciones = []
    for p in PENALIZACIONES:
        for metodo in METODOS:
            for semilla in SEMILLAS:
                ejecuciones.append(analizar_ejecucion(p, metodo, semilla))

    # COMPROBACIÓN OBLIGATORIA: si alguna partida no coincide con su test, se para aquí
    fallos = [e for e in ejecuciones if not (e["coincide_con_test"] and e["test_todas_iguales"])]
    if fallos:
        print("ERROR: estas ejecuciones no coinciden con rewards_test de su JSON:")
        for e in fallos:
            print(e["penalizacion"], e["metodo"], e["semilla"], "| partida:", e["recompensa"],
                  "| media test:", e["media_rewards_test"], "| test todas iguales:", e["test_todas_iguales"])
        sys.exit(1)
    print("Comprobación OK: las %d partidas coinciden con la media de rewards_test de su JSON."
          % len(ejecuciones))

    filas = []
    for p in PENALIZACIONES:
        for metodo in METODOS:
            grupo = [e for e in ejecuciones if e["penalizacion"] == p and e["metodo"] == metodo]
            filas.append(resumen_grupo(grupo))

    print()
    imprimir_tabla(filas)

    print("\nDetalle por ejecución")
    print("%-6s %-15s %-7s %-6s %-7s %-10s %-16s" % ("Penal.", "Método", "Semilla", "Pasos",
                                                     "Puntos", "Recompensa", "Final"))
    for e in ejecuciones:
        print("%-6s %-15s %-7d %-6d %-7s %-10s %-16s" % (formato(e["penalizacion"]), e["metodo"], e["semilla"],
                                                        e["pasos"], formato(e["puntos"]),
                                                        "%.2f" % e["recompensa"], e["final"]))

    salida = {
        "criterios": {
            "partida": "una partida voraz (ε = 0) por ejecución con jugar_partida_voraz de plot_policy.py",
            "entorno": "config['entorno'] guardada en el JSON de cada ejecución",
            "victoria": "meta (terminated) con puntos >= umbral_puntos",
            "finales": FINALES,
            "comprobacion": "|recompensa - media(rewards_test)| <= %g" % TOLERANCIA,
        },
        "resumen": filas,
        "ejecuciones": ejecuciones,
    }
    nombre = os.path.join("results", "analisis_penalizacion.json")
    with open(nombre, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    nombre_md = os.path.join("results", "tabla_penalizacion.md")
    nombre_csv = os.path.join("results", "tabla_penalizacion.csv")
    escribir_tabla_md(filas, nombre_md)
    escribir_tabla_csv(filas, nombre_csv)
    print("\nGuardado en", nombre, ",", nombre_md, "y", nombre_csv)
