import csv
import glob
import json
import os
import random
import sys

import numpy as np

from entorno.buscador_env import make_env
from scripts.entrenar_scripts.buscador_train import model_filename, AGENTES
from scripts.figuras_scripts.analisis_final import METODOS, NOMBRES, DDOF, VENTANA, UMBRAL_EXITO, episodio_hasta_umbral

# Análisis del experimento con lava mortal (nivel 2, semillas 10 a 19, results/lava/).
# 1) Muertes en lava y victorias del entrenamiento por tramos (lava_train, victorias_train).
# 2) Una partida voraz (ε = 0) con cada uno de los 30 modelos, comprobada con rewards_test.
# 3) Regla de comparación entre métodos (fijada antes de ver resultados).
# No entrena ni dibuja nada.

SEMILLAS = list(range(10, 20))
TOTAL_EPISODIOS = 20000
# Tramos de episodios (contando desde 1): (nombre, primer episodio, último episodio)
TRAMOS = [("1_20000", 1, 20000), ("1_5000", 1, 5000), ("15001_20000", 15001, 20000)]
FINALES = ["meta_con_umbral", "meta_sin_umbral", "lava", "tiempo_agotado"]
TOLERANCIA = 1e-9
# Medidas que se comparan entre pares de métodos (regla 4)
MEDIDAS_COMPARACION = [("muertes", "1_5000"), ("muertes", "15001_20000"), ("victorias", "15001_20000")]
PARES = [("qlearning", "sarsa"), ("qlearning", "expected_sarsa"), ("sarsa", "expected_sarsa")]


def formato(x):
    # sin decimales si es entero (p. ej. 36 y no 36.0)
    return "%d" % x if float(x).is_integer() else "%g" % x


def cargar_resultados_lava(metodo):
    # Solo los JSON de results/lava/: exactamente uno por semilla 10-19
    patron = os.path.join("results", "lava", "train_" + metodo + "_nivel2_semilla1[0-9]_*.json")
    nombres = sorted(glob.glob(patron))
    assert len(nombres) == len(SEMILLAS), "Se esperaban %d JSON y hay %d: %s" % (len(SEMILLAS), len(nombres), patron)
    resultados = []
    for nombre in nombres:
        with open(nombre, "r", encoding="utf-8") as f:
            d = json.load(f)
        config = d["config"]
        # la config guardada debe ser la del experimento con lava
        assert config["agente"] == metodo, nombre
        assert config["subcarpeta"] == "lava", nombre
        assert config["entorno"]["lava_mortal"] is True, nombre
        assert config["entorno"]["penalizacion_paso"] == 0, nombre
        assert len(d["lava_train"]) == TOTAL_EPISODIOS and len(d["victorias_train"]) == TOTAL_EPISODIOS, nombre
        # un episodio no puede acabar a la vez en lava y en victoria
        assert not any(l and v for l, v in zip(d["lava_train"], d["victorias_train"])), nombre
        resultados.append((nombre, d))
    # cada semilla 10-19 aparece una sola vez
    assert sorted(d["config"]["semilla"] for _, d in resultados) == SEMILLAS, metodo
    # mismos hiperparámetros en las 10 semillas
    hiper = set((d["config"]["params"]["alpha"], d["config"]["params"]["gamma"]) for _, d in resultados)
    assert len(hiper) == 1, metodo
    return resultados


def proporcion_tramo(lista, inicio, fin):
    # Proporción de True entre los episodios inicio..fin (contando desde 1, ambos incluidos)
    return float(np.mean(np.array(lista[inicio - 1:fin], dtype=float)))


def estadisticas(valores):
    valores = np.array(valores, dtype=float)
    return {"media": float(np.mean(valores)), "std": float(np.std(valores, ddof=DDOF)),
            "min": float(np.min(valores)), "max": float(np.max(valores))}


def jugar_partida_lava(agente, environment, seed):
    """
    Juega una partida voraz (ε = 0), como jugar_partida_voraz de plot_policy.py,
    pero devuelve también info['lava'] e info['victoria'] (con lava, terminated
    es True tanto en la meta como en la lava).
    """
    state, info = environment.reset(seed=seed)
    state_d = agente.clave_estado(state)
    pasos = 0
    total_reward = 0
    while True:
        action = int(np.argmax(agente.q_table[state_d]))  # Exploit
        next_state, reward, terminated, truncated, info = environment.step(action)
        total_reward += reward
        pasos += 1
        if terminated or truncated:
            break
        state_d = agente.clave_estado(next_state)
    return pasos, total_reward, info['puntos'], terminated, info['lava'], info['victoria']


def analizar_ejecucion(metodo, nombre_json, d):
    config = d["config"]
    seed = config["semilla"]
    modelo = model_filename(config)          # models/lava/qtable_...
    assert os.path.exists(modelo), modelo
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params=config["entorno"])
    agente = AGENTES[metodo](environment=environment, params=config["params"])
    agente.read_model(filename=modelo)
    pasos, total_reward, puntos, terminated, lava, victoria = jugar_partida_lava(agente, environment, seed)
    environment.close()

    # tipo de final: primero la lava (también da terminated), luego la meta con o sin umbral
    if lava:
        final = "lava"
    elif terminated and puntos >= config["entorno"]["umbral_puntos"]:
        final = "meta_con_umbral"
    elif terminated:
        final = "meta_sin_umbral"
    else:
        final = "tiempo_agotado"

    # COMPROBACIÓN: el test es determinista, así que la partida debe dar la media de rewards_test
    rewards_test = np.array(d["rewards_test"], dtype=float)
    media_test = float(np.mean(rewards_test))
    ejecucion = {
        "metodo": metodo,
        "semilla": seed,
        "modelo": modelo,
        "json": nombre_json,
        "pasos": pasos,
        "puntos": float(puntos),
        "recompensa": float(total_reward),
        "final": final,
        "media_rewards_test": media_test,
        "coincide_con_test": bool(abs(total_reward - media_test) <= TOLERANCIA),
        "test_todas_iguales": bool(np.all(np.abs(rewards_test - rewards_test[0]) <= TOLERANCIA)),
        "victoria_coincide": bool(victoria == (final == "meta_con_umbral")),
    }
    # entrenamiento: proporción de muertes en lava y de victorias en cada tramo
    for tramo, inicio, fin in TRAMOS:
        ejecucion["muertes_" + tramo] = proporcion_tramo(d["lava_train"], inicio, fin)
        ejecucion["victorias_" + tramo] = proporcion_tramo(d["victorias_train"], inicio, fin)
    return ejecucion


def resumen_metodo(ejecuciones, d):
    fila = {"metodo": ejecuciones[0]["metodo"], "n_semillas": len(ejecuciones),
            "alpha": d["config"]["params"]["alpha"], "gamma": d["config"]["params"]["gamma"]}
    # entrenamiento: media ± desviación entre semillas y mínimo-máximo
    for medida in ["muertes", "victorias"]:
        for tramo, _, _ in TRAMOS:
            clave = medida + "_" + tramo
            e = estadisticas([x[clave] for x in ejecuciones])
            for k in e:
                fila[clave + "_" + k] = e[k]
    # test voraz: cuántas semillas acaban de cada forma
    for final in FINALES:
        fila["test_" + final] = int(sum(x["final"] == final for x in ejecuciones))
    pasos = np.array([x["pasos"] for x in ejecuciones])
    puntos = np.array([x["puntos"] for x in ejecuciones])
    recompensas = np.array([x["recompensa"] for x in ejecuciones])
    fila["pasos_mediana"] = float(np.median(pasos))
    fila["pasos_min"] = int(np.min(pasos))
    fila["pasos_max"] = int(np.max(pasos))
    fila["puntos_mediana"] = float(np.median(puntos))
    fila["puntos_min"] = float(np.min(puntos))
    fila["puntos_max"] = float(np.max(puntos))
    fila["recompensa_media"] = float(np.mean(recompensas))
    fila["recompensa_std"] = float(np.std(recompensas, ddof=DDOF))
    return fila


def comparaciones(filas):
    # Regla 4: si |diferencia de medias| < la MAYOR de las dos desviaciones, no se afirma diferencia
    por_metodo = {f["metodo"]: f for f in filas}
    salida = []
    for medida, tramo in MEDIDAS_COMPARACION:
        clave = medida + "_" + tramo
        for a, b in PARES:
            diferencia = por_metodo[a][clave + "_media"] - por_metodo[b][clave + "_media"]
            desviacion = max(por_metodo[a][clave + "_std"], por_metodo[b][clave + "_std"])
            salida.append({
                "medida": clave, "metodo_a": a, "metodo_b": b,
                "diferencia": float(diferencia), "mayor_desviacion": float(desviacion),
                "conclusion": "no se afirma diferencia" if abs(diferencia) < desviacion else "diferencia",
            })
    return salida


def celda_estadistica(f, clave):
    return "%.3f ± %.3f [%.3f-%.3f]" % (f[clave + "_media"], f[clave + "_std"], f[clave + "_min"], f[clave + "_max"])


CABECERA_TRAIN = ["Método", "Muertes en lava ep. 1-20000", "Muertes en lava ep. 1-5000",
                  "Muertes en lava ep. 15001-20000", "Victorias ep. 1-20000", "Victorias ep. 1-5000",
                  "Victorias ep. 15001-20000"]
CABECERA_TEST = ["Método", "Meta con umbral", "Meta sin umbral", "Lava", "Tiempo agotado",
                 "Pasos: mediana [mín-máx]", "Puntos: mediana [mín-máx]", "Recompensa: media ± desv."]
CABECERA_COMP = ["Medida", "Método A", "Método B", "Diferencia de medias (A - B)",
                 "Mayor desviación", "Conclusión"]


def celdas_train(f):
    celdas = [NOMBRES[f["metodo"]]]
    for medida in ["muertes", "victorias"]:
        for tramo, _, _ in TRAMOS:
            celdas.append(celda_estadistica(f, medida + "_" + tramo))
    return celdas


def celdas_test(f):
    n = f["n_semillas"]
    return [NOMBRES[f["metodo"]]] + ["%d/%d" % (f["test_" + final], n) for final in FINALES] + [
        "%s [%d-%d]" % (formato(f["pasos_mediana"]), f["pasos_min"], f["pasos_max"]),
        "%s [%s-%s]" % (formato(f["puntos_mediana"]), formato(f["puntos_min"]), formato(f["puntos_max"])),
        "%.2f ± %.2f" % (f["recompensa_media"], f["recompensa_std"]),
    ]


def celdas_comp(c):
    return [c["medida"].replace("_", " ep. ", 1).replace("_", "-"), NOMBRES[c["metodo_a"]], NOMBRES[c["metodo_b"]],
            "%.3f" % c["diferencia"], "%.3f" % c["mayor_desviacion"], c["conclusion"]]


def lineas_tabla_md(cabecera, filas):
    lineas = ["| " + " | ".join(cabecera) + " |", "|" + "---|" * len(cabecera)]
    for celdas in filas:
        # Coma decimal (memoria en español); los guiones de los rangos no se tocan
        lineas.append("| " + " | ".join(c.replace(".", ",") for c in celdas) + " |")
    return lineas


def escribir_tabla_md(filas, comps, config, nombre):
    lineas = ["Tabla 1. Entrenamiento con lava mortal (proporción de episodios por semilla; "
              "media ± desviación [mín-máx] entre 10 semillas)", ""]
    lineas += lineas_tabla_md(CABECERA_TRAIN, [celdas_train(f) for f in filas])
    lineas += ["", "Tabla 2. Test voraz (ε = 0): una partida por modelo (10 semillas por método)", ""]
    lineas += lineas_tabla_md(CABECERA_TEST, [celdas_test(f) for f in filas])
    lineas += ["", "Tabla 3. Comparación entre métodos (regla fijada antes de ver resultados)", ""]
    lineas += lineas_tabla_md(CABECERA_COMP, [celdas_comp(c) for c in comps])
    lineas += [
        "",
        "Notas:",
        "- Nivel %d con lava mortal (pisar lava: %g y acaba), umbral de %d puntos, límite de %d pasos, "
        "penalización por paso %g, %d episodios de entrenamiento, semillas 10-19 (10 semillas por método)."
        % (config["entorno"]["nivel"], config["entorno"]["recompensa_lava"], config["entorno"]["umbral_puntos"],
           config["entorno"]["limite_pasos"], config["entorno"]["penalizacion_paso"],
           config["total_episodes_train"]),
        "- Hiperparámetros: los de final.yaml (" + "; ".join(
            "%s α = %g, γ = %g" % (NOMBRES[f["metodo"]], f["alpha"], f["gamma"]) for f in filas) + ").",
        "- Tabla 1: para cada semilla se calcula la proporción de episodios del tramo que acaban en lava "
        "(lava_train) o en victoria (victorias_train); después, media ± desviación (ddof = %d) y mínimo-máximo "
        "entre las 10 semillas." % DDOF,
        "- Las muertes del entrenamiento se miden con exploración (epsilon), así que describen el "
        "comportamiento mientras aprende, no el de la política final.",
        "- Tabla 2: una partida voraz por modelo con el entorno de su JSON; el test es determinista y su "
        "recompensa coincide con la media de rewards_test del JSON. Las cuatro primeras columnas cuentan "
        "cuántas semillas acaban de cada forma. Victoria: meta con puntos ≥ umbral.",
        "- Tabla 3: para cada par de métodos se compara la diferencia de medias con la mayor de las dos "
        "desviaciones entre semillas (ddof = %d). Si |diferencia| < esa desviación, no se afirma diferencia." % DDOF,
    ]
    with open(nombre, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


def escribir_tabla_csv(filas, nombre):
    # Números sin formatear, con punto decimal
    columnas = list(filas[0].keys())
    with open(nombre, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columnas)
        for fila in filas:
            writer.writerow([fila[c] for c in columnas])


def imprimir_tablas(filas, comps):
    print("\nTabla 1. Entrenamiento (proporción por semilla: media ± desv. [mín-máx], ddof=%d)" % DDOF)
    for f in filas:
        print(NOMBRES[f["metodo"]])
        for cabecera, celda in zip(CABECERA_TRAIN[1:], celdas_train(f)[1:]):
            print("   %-33s %s" % (cabecera, celda))

    print("\nTabla 2. Test voraz (una partida por modelo)")
    plantilla = "%-15s %-9s %-9s %-6s %-8s %-13s %-13s %-14s"
    cabecera = plantilla % ("Método", "Meta+umb", "Meta-umb", "Lava", "Tiempo", "Pasos med[mm]",
                            "Puntos med[mm]", "Recompensa")
    print(cabecera)
    print("-" * len(cabecera))
    for f in filas:
        print(plantilla % tuple(celdas_test(f)))

    print("\nTabla 3. Comparación entre métodos")
    plantilla = "%-26s %-15s %-15s %-11s %-10s %-24s"
    print(plantilla % ("Medida", "A", "B", "Dif. A-B", "Mayor std", "Conclusión"))
    for c in comps:
        print(plantilla % tuple(celdas_comp(c)))


if __name__ == "__main__":
    ejecuciones = []
    configs = {}
    episodio_umbral = {}
    for metodo in METODOS:
        resultados = cargar_resultados_lava(metodo)
        configs[metodo] = resultados[0][1]
        episodio_umbral[metodo] = {}
        for nombre_json, d in resultados:
            ejecuciones.append(analizar_ejecucion(metodo, nombre_json, d))
            # primer episodio en que la ventana de VENTANA episodios llega a UMBRAL_EXITO de victorias (None si nunca)
            episodio_umbral[metodo][str(d["config"]["semilla"])] = episodio_hasta_umbral(d["victorias_train"])
    print("Comprobación OK: 10 JSON por método en results/lava/, semillas 10-19, lava_mortal = True, "
          "penalizacion_paso = 0, 20000 episodios y mismos α y γ en cada método.")

    # COMPROBACIÓN OBLIGATORIA: si alguna partida no coincide con su test, se para aquí
    fallos = [e for e in ejecuciones
              if not (e["coincide_con_test"] and e["test_todas_iguales"] and e["victoria_coincide"])]
    if fallos:
        print("ERROR: estas ejecuciones no coinciden con su JSON:")
        for e in fallos:
            print(e["metodo"], e["semilla"], "| partida:", e["recompensa"], "| media test:", e["media_rewards_test"],
                  "| test todas iguales:", e["test_todas_iguales"], "| victoria coincide:", e["victoria_coincide"])
        sys.exit(1)
    print("Comprobación OK: las %d partidas voraces coinciden con la media de rewards_test de su JSON "
          "(las 100 partidas de test son iguales y info['victoria'] cuadra con el final)." % len(ejecuciones))

    filas = []
    for metodo in METODOS:
        grupo = [e for e in ejecuciones if e["metodo"] == metodo]
        filas.append(resumen_metodo(grupo, configs[metodo]))
    comps = comparaciones(filas)
    imprimir_tablas(filas, comps)

    print("\nDetalle por ejecución")
    print("%-15s %-7s %-6s %-7s %-10s %-16s %-9s %-9s %-9s" % ("Método", "Semilla", "Pasos", "Puntos", "Recompensa",
                                                               "Final", "Muer.1-5k", "Muer.15k+", "Vict.15k+"))
    for e in ejecuciones:
        print("%-15s %-7d %-6d %-7s %-10s %-16s %-9.3f %-9.3f %-9.3f" % (
            e["metodo"], e["semilla"], e["pasos"], formato(e["puntos"]), "%.2f" % e["recompensa"], e["final"],
            e["muertes_1_5000"], e["muertes_15001_20000"], e["victorias_15001_20000"]))

    print("\nEpisodio hasta el umbral (victorias >= %g en una ventana de %d episodios; None si nunca)"
          % (UMBRAL_EXITO, VENTANA))
    for metodo in METODOS:
        print("%-15s %s" % (metodo, episodio_umbral[metodo]))

    salida = {
        "criterios": {
            "archivos": "results/lava/train_<metodo>_nivel2_semilla1[0-9]_*.json (10 por método)",
            "tramos_entrenamiento": TRAMOS,
            "estadisticas": "media ± desviación (ddof = %d) y mínimo-máximo entre semillas" % DDOF,
            "partida": "una partida voraz (ε = 0) por modelo con jugar_partida_lava (este script)",
            "finales": FINALES,
            "comprobacion": "|recompensa - media(rewards_test)| <= %g" % TOLERANCIA,
            "regla_comparacion": "si |diferencia de medias| < mayor de las dos desviaciones (ddof = %d), "
                                 "no se afirma diferencia" % DDOF,
            "nota": "las muertes del entrenamiento se miden con exploración (epsilon): describen el "
                    "comportamiento mientras aprende, no el de la política final",
        },
        "resumen": filas,
        "comparaciones": comps,
        "ejecuciones": ejecuciones,
        "episodio_umbral": {
            "criterio": "primer episodio e (desde 1, e >= %d) con victorias en los últimos %d episodios "
                        ">= %g (episodio_hasta_umbral de analisis_final.py); null si nunca" % (VENTANA, VENTANA, UMBRAL_EXITO),
            "ventana": VENTANA,
            "umbral": UMBRAL_EXITO,
            "por_metodo": episodio_umbral,
        },
    }
    nombre = os.path.join("results", "analisis_lava.json")
    with open(nombre, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    nombre_md = os.path.join("results", "tabla_lava.md")
    nombre_csv = os.path.join("results", "tabla_lava.csv")
    escribir_tabla_md(filas, comps, configs[METODOS[0]]["config"], nombre_md)
    escribir_tabla_csv(filas, nombre_csv)
    print("\nGuardado en", nombre, ",", nombre_md, "y", nombre_csv)
