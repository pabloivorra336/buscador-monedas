import glob
import json
import os

import numpy as np

# Análisis del experimento final (nivel 2, semillas 10 a 19).
# Solo lee los JSON de results/; no entrena ni dibuja nada.

METODOS = ["qlearning", "sarsa", "expected_sarsa"]
VENTANA = 100          # episodios de la ventana móvil
UMBRAL_EXITO = 0.8     # tasa de victorias para dar el umbral por alcanzado
RECOMPENSA_VICTORIA = 15  # con penalizacion_paso = 0: victoria <=> recompensa >= 15
DDOF = 1               # desviación típica muestral entre semillas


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
            "episodio_umbral": episodio_hasta_umbral(d["victorias_train"]),
            "tiempo_train_s": d["tiempo_train_s"],
        })

    test = np.array([s["test_media"] for s in por_semilla])
    exito = np.array([s["exito_final_train"] for s in por_semilla])
    umbrales = [s["episodio_umbral"] for s in por_semilla if s["episodio_umbral"] is not None]
    tiempos = np.array([s["tiempo_train_s"] for s in por_semilla])

    resumen = {
        "n_semillas": len(por_semilla),
        "test_media": float(np.mean(test)),
        "test_std": float(np.std(test, ddof=DDOF)),
        "test_min": float(np.min(test)),
        "test_max": float(np.max(test)),
        "semillas_que_ganan_test": int(sum(s["gana_test"] for s in por_semilla)),
        "exito_final_train_media": float(np.mean(exito)),
        "episodio_umbral_mediana": float(np.median(umbrales)) if umbrales else None,
        "semillas_sin_umbral": len(por_semilla) - len(umbrales),
        "tiempo_train_medio_s": float(np.mean(tiempos)),
    }
    return {"resumen": resumen, "por_semilla": por_semilla}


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
    with open(nombre, "w") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    print("\nGuardado en", nombre)
