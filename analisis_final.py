import csv
import glob
import json
import os

import numpy as np

# Análisis del experimento final (nivel 2, semillas 10 a 19).
# Solo lee los JSON de results/; no entrena ni dibuja nada.

METODOS = ["qlearning", "sarsa", "expected_sarsa"]
VENTANA = 100          # episodios de la ventana móvil
UMBRAL_EXITO = 0.8     # tasa de victorias para dar el umbral por alcanzado
# Victoria = llegar a la meta con >= 5 puntos. Eso da puntos + 10 >= 15.
# Ninguna otra partida llega a 15: la suma máxima de monedas (3 oros + 3 cobres = 12) es menor.
# Solo vale con penalizacion_paso = 0 (la penalización restaría en cada paso).
RECOMPENSA_VICTORIA = 15
DDOF = 1               # desviación típica muestral entre semillas
TRAMO_INICIO = 15000   # tramo del entrenamiento para el éxito medio: episodios 15001 a 20000
TRAMO_FIN = 20000
NOMBRES = {"aleatorio": "Aleatorio", "heuristico": "Heurístico", "qlearning": "Q-learning",
           "sarsa": "SARSA", "expected_sarsa": "Expected SARSA"}


def cargar_resultados(metodo):
    # Solo los 10 JSON del experimento final de este método
    patron = os.path.join("results", "train_" + metodo + "_nivel2_semilla1[0-9]_*.json")
    resultados = []
    for nombre in sorted(glob.glob(patron)):
        with open(nombre, "r") as f:
            resultados.append(json.load(f))
    return resultados


def episodio_hasta_umbral(victorias):
    # Primer episodio e (contando desde 1, e >= VENTANA) en el que la tasa de
    # victorias de los últimos VENTANA episodios es >= UMBRAL_EXITO
    victorias = np.array(victorias, dtype=float)
    acumulado = np.cumsum(victorias)
    for e in range(VENTANA, len(victorias) + 1):
        ganadas = acumulado[e - 1] - (acumulado[e - VENTANA - 1] if e > VENTANA else 0)
        if ganadas / VENTANA >= UMBRAL_EXITO:
            return e
    return None


def analizar_metodo(metodo):
    resultados = cargar_resultados(metodo)
    por_semilla = []
    for d in resultados:
        assert d["config"]["entorno"]["penalizacion_paso"] == 0
        rewards_test = np.array(d["rewards_test"], dtype=float)
        victorias_test = rewards_test >= RECOMPENSA_VICTORIA
        por_semilla.append({
            "semilla": d["config"]["semilla"],
            "test_media": float(np.mean(rewards_test)),
            "test_tasa_victorias": float(np.mean(victorias_test)),
            "gana_test": bool(np.all(victorias_test)),
            "exito_final_train": float(np.mean(d["victorias_train"][-VENTANA:])),
            "exito_tramo_train": float(np.mean(d["victorias_train"][TRAMO_INICIO:TRAMO_FIN])),
            "episodio_umbral": episodio_hasta_umbral(d["victorias_train"]),
            "tiempo_train_s": d["tiempo_train_s"],
        })

    # Hiperparámetros: deben ser los mismos en las 10 semillas
    hiper = set((d["config"]["params"]["alpha"], d["config"]["params"]["gamma"]) for d in resultados)
    assert len(hiper) == 1
    alpha, gamma = hiper.pop()

    test = np.array([s["test_media"] for s in por_semilla])
    exito = np.array([s["exito_final_train"] for s in por_semilla])
    exito_tramo = np.array([s["exito_tramo_train"] for s in por_semilla])
    umbrales = [s["episodio_umbral"] for s in por_semilla if s["episodio_umbral"] is not None]
    tiempos = np.array([s["tiempo_train_s"] for s in por_semilla])

    resumen = {
        "alpha": alpha,
        "gamma": gamma,
        "n_semillas": len(por_semilla),
        "test_media": float(np.mean(test)),
        "test_std": float(np.std(test, ddof=DDOF)),
        "test_min": float(np.min(test)),
        "test_max": float(np.max(test)),
        "semillas_que_ganan_test": int(sum(s["gana_test"] for s in por_semilla)),
        "partidas_test": int(sum(len(d["rewards_test"]) for d in resultados)),
        "partidas_ganadas_test": int(sum(np.sum(np.array(d["rewards_test"]) >= RECOMPENSA_VICTORIA)
                                         for d in resultados)),
        "exito_final_train_media": float(np.mean(exito)),
        "exito_tramo_train_media": float(np.mean(exito_tramo)),
        "episodio_umbral_mediana": float(np.median(umbrales)) if umbrales else None,
        "episodio_umbral_min": int(np.min(umbrales)) if umbrales else None,
        "episodio_umbral_max": int(np.max(umbrales)) if umbrales else None,
        "semillas_sin_umbral": len(por_semilla) - len(umbrales),
        "tiempo_train_medio_s": float(np.mean(tiempos)),
    }
    return {"resumen": resumen, "por_semilla": por_semilla}


def analizar_referencias():
    # Las listas rewards_aleatorio y rewards_heuristico son iguales en los tres
    # métodos de una misma semilla: se coge una por semilla (10 x 100 partidas)
    listas = {"aleatorio": {}, "heuristico": {}}
    for metodo in METODOS:
        for d in cargar_resultados(metodo):
            semilla = d["config"]["semilla"]
            for ref in listas:
                lista = d["rewards_" + ref]
                if semilla in listas[ref]:
                    assert listas[ref][semilla] == lista
                listas[ref][semilla] = lista

    referencias = {}
    for ref in listas:
        rewards = np.array([r for s in sorted(listas[ref]) for r in listas[ref][s]], dtype=float)
        referencias[ref] = {
            "n_partidas": len(rewards),
            "test_media": float(np.mean(rewards)),
            "test_std": float(np.std(rewards, ddof=DDOF)),
            "test_min": float(np.min(rewards)),
            "test_max": float(np.max(rewards)),
            "victorias": int(np.sum(rewards >= RECOMPENSA_VICTORIA)),
            "tasa_victorias": float(np.mean(rewards >= RECOMPENSA_VICTORIA)),
        }
    return referencias


def filas_tabla(analisis, referencias):
    # Una fila por método, con números sin formatear (None = no aplica)
    filas = []
    for ref in ["aleatorio", "heuristico"]:
        r = referencias[ref]
        filas.append({
            "metodo": NOMBRES[ref], "alpha": None, "gamma": None,
            "test_media": r["test_media"], "test_std": r["test_std"],
            "test_min": r["test_min"], "test_max": r["test_max"],
            "victorias": r["victorias"], "total": r["n_partidas"],
            "tasa_victorias": r["tasa_victorias"],
            "exito_final": None, "exito_tramo": None,
            "umbral_mediana": None, "umbral_min": None, "umbral_max": None,
            "umbral_alcanzan": None, "n_semillas": None, "tiempo_s": None,
        })
    for metodo in METODOS:
        r = analisis[metodo]["resumen"]
        filas.append({
            "metodo": NOMBRES[metodo], "alpha": r["alpha"], "gamma": r["gamma"],
            "test_media": r["test_media"], "test_std": r["test_std"],
            "test_min": r["test_min"], "test_max": r["test_max"],
            "victorias": r["partidas_ganadas_test"], "total": r["partidas_test"],
            "tasa_victorias": r["partidas_ganadas_test"] / r["partidas_test"],
            "exito_final": r["exito_final_train_media"],
            "exito_tramo": r["exito_tramo_train_media"],
            "umbral_mediana": r["episodio_umbral_mediana"],
            "umbral_min": r["episodio_umbral_min"], "umbral_max": r["episodio_umbral_max"],
            "umbral_alcanzan": r["n_semillas"] - r["semillas_sin_umbral"],
            "n_semillas": r["n_semillas"],
            "tiempo_s": r["tiempo_train_medio_s"],
        })
    return filas


def celdas_texto(f):
    # Celdas de la tabla en texto (con punto decimal)
    if f["alpha"] is None:
        hiper = "-"
    else:
        hiper = "α = %.2f, γ = %.2f" % (f["alpha"], f["gamma"])
    if f["umbral_alcanzan"] is None:
        umbral = "-"
    elif f["umbral_alcanzan"] == 0:
        umbral = "no alcanzado (0/%d)" % f["n_semillas"]
    else:
        umbral = "%.0f [%d-%d] (%d/%d)" % (f["umbral_mediana"], f["umbral_min"], f["umbral_max"],
                                           f["umbral_alcanzan"], f["n_semillas"])
    return [
        f["metodo"],
        hiper,
        "%.2f ± %.2f" % (f["test_media"], f["test_std"]),
        "%.0f / %.0f" % (f["test_min"], f["test_max"]),
        "%.1f %% (%d/%d)" % (100 * f["tasa_victorias"], f["victorias"], f["total"]),
        "-" if f["exito_final"] is None else "%.3f" % f["exito_final"],
        "-" if f["exito_tramo"] is None else "%.3f" % f["exito_tramo"],
        umbral,
        "-" if f["tiempo_s"] is None else "%.1f" % f["tiempo_s"],
    ]


CABECERA = ["Método", "Hiperparámetros", "Test voraz (media ± desv.)", "Test mín / máx",
            "Partidas ganadas en test (%)","Éxito train (últimos %d ep.)" % VENTANA,
            "Éxito train (ep. %d-%d)" % (TRAMO_INICIO + 1, TRAMO_FIN),
            "Ep. hasta umbral: mediana [mín-máx] (alcanzan)", "Tiempo medio train (s)"]


def escribir_tabla_md(filas, nombre):
    with open(os.path.join("results", "hardware_final.json"), "r", encoding="utf-8") as f:
        hw = json.load(f)
    config = cargar_resultados(METODOS[0])[0]["config"]
    lineas =["| " + " | ".join(CABECERA) + " |",
              "|" + "---|" * len(CABECERA)]
    for f in filas:
        # Coma decimal (memoria en español)
        celdas = [c.replace(".", ",") for c in celdas_texto(f)]
        lineas.append("| " + " | ".join(celdas) + " |")
    lineas += [
        "",
        "Notas:",
        "- Nivel %d (umbral de %d puntos, límite de %d pasos, penalización por paso %g), "
        "%d episodios de entrenamiento, semillas 10-19 (10 semillas)."
        % (config["entorno"]["nivel"], config["entorno"]["umbral_puntos"],
           config["entorno"]["limite_pasos"], config["entorno"]["penalizacion_paso"],
           config["total_episodes_train"]),
        "- Q-learning, SARSA y Expected SARSA: test voraz (ε = 0) de 100 partidas por semilla; "
        "media ± desviación (ddof = %d) de la media de cada semilla." % DDOF,
        "- Aleatorio y heurístico: %d partidas (100 por semilla); media ± desviación (ddof = %d) "
        "de todas las partidas." % (filas[0]["total"], DDOF),
        "- Partidas ganadas en test: partidas con recompensa ≥ %d sobre el total de partidas "
        "(10 semillas x 100 partidas = 1000 en todas las filas). En los agentes el test voraz es "
        "determinista, así que las 100 partidas de una semilla dan el mismo resultado."
        % RECOMPENSA_VICTORIA,
        "- Umbral de rendimiento: tasa de victorias ≥ %d %% en una ventana móvil de %d episodios."
        % (int(UMBRAL_EXITO * 100), VENTANA),
        "- Hardware: %s, %d núcleos lógicos, %s GB de RAM, %s, Python %s (solo CPU)."
        % (hw["cpu"], hw["nucleos_logicos"], str(hw["ram_gb"]).replace(".", ","),
           hw["sistema_operativo"], hw["python"]),
    ]
    with open(nombre, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


def escribir_tabla_csv(filas, nombre):
    # Números sin formatear, con punto decimal; vacío = no aplica
    columnas = ["metodo", "alpha", "gamma", "test_media", "test_std", "test_min", "test_max",
                "victorias", "total", "tasa_victorias", "exito_final", "exito_tramo",
                "umbral_mediana", "umbral_min", "umbral_max", "umbral_alcanzan", "n_semillas",
                "tiempo_s"]
    with open(nombre, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columnas)
        for fila in filas:
            writer.writerow(["" if fila[c] is None else fila[c] for c in columnas])


def imprimir_tabla(analisis):
    print("\nResumen por método (nivel 2, semillas 10-19, std con ddof=%d)" % DDOF)
    cabecera = "%-15s %-16s %-12s %-10s %-10s %-11s %-9s %-9s" % (
        "Método", "Test media±std", "Test min/max", "Ganan test",
        "Éxito tr.", "Ep. umbral", "Sin umbr.", "Tiempo s")
    print(cabecera)
    print("-" * len(cabecera))
    for metodo in METODOS:
        r = analisis[metodo]["resumen"]
        mediana = "-" if r["episodio_umbral_mediana"] is None else "%.0f" % r["episodio_umbral_mediana"]
        print("%-15s %-16s %-12s %-10s %-10s %-11s %-9s %-9s" % (
            metodo,
            "%.2f ± %.2f" % (r["test_media"], r["test_std"]),
            "%.0f / %.0f" % (r["test_min"], r["test_max"]),
            "%d/%d" % (r["semillas_que_ganan_test"], r["n_semillas"]),
            "%.3f" % r["exito_final_train_media"],
            mediana,
            "%d" % r["semillas_sin_umbral"],
            "%.1f" % r["tiempo_train_medio_s"]))

    print("\nDetalle por semilla")
    print("%-15s %-7s %-10s %-10s %-10s %-14s" % (
        "Método", "Semilla", "Test", "Gana", "Éxito tr.", "Ep. umbral"))
    for metodo in METODOS:
        for s in analisis[metodo]["por_semilla"]:
            umbral = "no alcanzado" if s["episodio_umbral"] is None else str(s["episodio_umbral"])
            print("%-15s %-7d %-10.2f %-10s %-10.3f %-14s" % (
                metodo, s["semilla"], s["test_media"], "sí" if s["gana_test"] else "no",
                s["exito_final_train"], umbral))


if __name__ == "__main__":
    analisis = {}
    for metodo in METODOS:
        analisis[metodo] = analizar_metodo(metodo)

    imprimir_tabla(analisis)

    salida = {
        "criterios": {
            "archivos": "results/train_<metodo>_nivel2_semilla1[0-9]_*.json",
            "victoria_test": "recompensa >= %d (penalizacion_paso = 0)" % RECOMPENSA_VICTORIA,
            "gana_test": "todas las partidas de test de la semilla son victoria",
            "std_entre_semillas_ddof": DDOF,
            "exito_final_train": "media de victorias_train en los últimos %d episodios" % VENTANA,
            "episodio_umbral": "primer e >= %d con tasa de victorias en los últimos %d episodios >= %.1f"
                               % (VENTANA, VENTANA, UMBRAL_EXITO),
        },
        "metodos": analisis,
    }
    nombre = os.path.join("results", "analisis_final.json")
    with open(nombre, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    print("\nGuardado en", nombre)

    # Tabla final para la memoria: .md (coma decimal) y .csv (punto decimal)
    filas = filas_tabla(analisis, analizar_referencias())
    nombre_md = os.path.join("results", "tabla_final.md")
    nombre_csv = os.path.join("results", "tabla_final.csv")
    escribir_tabla_md(filas, nombre_md)
    escribir_tabla_csv(filas, nombre_csv)
    print("Guardado en", nombre_md, "y", nombre_csv)
