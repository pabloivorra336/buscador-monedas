import glob
import json
import os
import random
import sys
import time

import numpy as np

from entorno.buscador_env import make_env
from scripts.entrenar_scripts.buscador_train import model_filename, AGENTES
from scripts.figuras_scripts.analisis_final import METODOS, NOMBRES, DDOF, VENTANA, UMBRAL_EXITO, episodio_hasta_umbral
from scripts.figuras_scripts.analisis_lava import jugar_partida_lava, proporcion_tramo, estadisticas, formato, lineas_tabla_md

# Comparación de los 4 casos (nivel 2, semillas 10 a 19, 3 métodos).
# Criterios fijados antes de ver resultados.
# Solo lee los JSON y vuelve a jugar una partida voraz con cada modelo; no entrena ni dibuja.

SEMILLAS = list(range(10, 20))
TOTAL_EPISODIOS = 20000
TOTAL_TEST = 100
TOLERANCIA = 1e-9
# (número, descripción, subcarpeta, lava_mortal, penalizacion_paso)
CASOS = [
    (1, "sin lava mortal, penalización 0", "", False, 0),
    (2, "lava mortal, penalización 0", "lava", True, 0),
    (3, "sin lava mortal, penalización -0.25", os.path.join("penalizacion", "paso_-0.25"), False, -0.25),
    (4, "lava mortal, penalización -0.25", "lava_penalizacion", True, -0.25),
]
# Pares comparados (solo estos): diferencia = primer caso - segundo caso
PARES_CASOS = [(1, 2), (1, 3), (3, 4), (2, 4)]
# Tramos de muertes en lava (Paso 23): el total es solo descriptivo
TRAMOS_MUERTES = [("1_20000", 1, 20000), ("1_5000", 1, 5000), ("15001_20000", 15001, 20000)]
# Medidas a las que se aplica la regla: (clave, nombre en la tabla, solo con lava mortal)
MEDIDAS = [
    ("victoria_test", "Victoria en test", False),
    ("pasos_test", "Pasos en test", False),
    ("puntos_test", "Puntos en test", False),
    ("episodio_umbral", "Episodio al 80 % de victorias", False),
    ("victorias_15001_20000", "Victorias episodios 15001-20000", False),
    ("muertes_1_5000", "Muertes en lava episodios 1-5000", True),
    ("muertes_15001_20000", "Muertes en lava episodios 15001-20000", True),
]
# Claves del entorno que cambian entre casos (los interruptores)
INTERRUPTORES = ["lava_mortal", "recompensa_lava", "penalizacion_paso"]


def cargar_caso(caso, metodo):
    numero, _, subcarpeta, lava_mortal, penalizacion = caso
    patron = os.path.join("results", subcarpeta, "train_" + metodo + "_nivel2_semilla1[0-9]_*.json")
    nombres = sorted(glob.glob(patron))
    assert len(nombres) == len(SEMILLAS), "Caso %d: se esperaban %d JSON y hay %d: %s" % (
        numero, len(SEMILLAS), len(nombres), patron)
    resultados = []
    for nombre in nombres:
        with open(nombre, "r", encoding="utf-8") as f:
            d = json.load(f)
        config = d["config"]
        entorno = config["entorno"]
        assert config["agente"] == metodo, nombre
        # interruptores del caso (sin la clave lava_mortal = False, como en el wrapper)
        assert entorno.get("lava_mortal", False) is lava_mortal, nombre
        assert entorno["penalizacion_paso"] == penalizacion, nombre
        if lava_mortal:
            assert entorno["recompensa_lava"] == -10, nombre
        # la subcarpeta guardada coincide con la carpeta del caso (el caso 1 no la tiene)
        assert os.path.normpath(config.get("subcarpeta", "")) == os.path.normpath(subcarpeta) \
            if subcarpeta else "subcarpeta" not in config, nombre
        # mismo entorno salvo los interruptores y mismo número de episodios
        assert entorno["nivel"] == 2 and entorno["limite_pasos"] == 50 and entorno["umbral_puntos"] == 5, nombre
        assert config["total_episodes_train"] == TOTAL_EPISODIOS, nombre
        assert config["total_episodes_test"] == TOTAL_TEST and len(d["rewards_test"]) == TOTAL_TEST, nombre
        assert len(d["victorias_train"]) == TOTAL_EPISODIOS, nombre
        if lava_mortal:
            assert len(d["lava_train"]) == TOTAL_EPISODIOS, nombre
            # un episodio no puede acabar a la vez en lava y en victoria
            assert not any(l and v for l, v in zip(d["lava_train"], d["victorias_train"])), nombre
        assert os.path.exists(model_filename(config)), model_filename(config)
        resultados.append((nombre, d))
    # cada semilla 10-19 aparece una sola vez
    assert sorted(d["config"]["semilla"] for _, d in resultados) == SEMILLAS, (numero, metodo)
    return resultados


def comprobar_iguales(todos):
    # todos: lista de (caso, metodo, nombre, d) con las 120 ejecuciones
    for metodo in METODOS:
        params = set(json.dumps(d["config"]["params"], sort_keys=True) for _, m, _, d in todos if m == metodo)
        assert len(params) == 1, "Distintos params en %s: %s" % (metodo, params)
    entornos = set(json.dumps({k: v for k, v in d["config"]["entorno"].items() if k not in INTERRUPTORES},
                              sort_keys=True) for _, _, _, d in todos)
    assert len(entornos) == 1, "Distinto entorno (sin interruptores): %s" % entornos


def analizar_ejecucion(caso, metodo, nombre_json, d):
    config = d["config"]
    seed = config["semilla"]
    modelo = model_filename(config)
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params=config["entorno"])
    agente = AGENTES[metodo](environment=environment, params=config["params"])
    agente.read_model(filename=modelo)
    pasos, total_reward, puntos, terminated, lava, victoria = jugar_partida_lava(agente, environment, seed)
    environment.close()

    rewards_test = np.array(d["rewards_test"], dtype=float)
    media_test = float(np.mean(rewards_test))
    ejecucion = {
        "caso": caso[0],
        "metodo": metodo,
        "semilla": seed,
        "modelo": modelo,
        "json": nombre_json,
        "victoria_test": int(victoria),
        "lava_test": int(lava),
        "pasos_test": pasos,
        "puntos_test": float(puntos),
        "recompensa_test": float(total_reward),
        "media_rewards_test": media_test,
        "coincide_con_test": bool(abs(total_reward - media_test) <= TOLERANCIA),
        "test_todas_iguales": bool(np.all(np.abs(rewards_test - rewards_test[0]) <= TOLERANCIA)),
        "episodio_umbral": episodio_hasta_umbral(d["victorias_train"]),
        "victorias_15001_20000": proporcion_tramo(d["victorias_train"], 15001, 20000),
    }
    # muertes en lava del entrenamiento: solo con lava mortal
    for tramo, inicio, fin in TRAMOS_MUERTES:
        ejecucion["muertes_" + tramo] = proporcion_tramo(d["lava_train"], inicio, fin) if caso[3] else None
    return ejecucion


def resumen(ejecuciones):
    # Media ± desviación (ddof = 1) y mínimo-máximo entre las 10 semillas de un caso y método
    fila = {"caso": ejecuciones[0]["caso"], "metodo": ejecuciones[0]["metodo"], "n_semillas": len(ejecuciones),
            "victorias_test": int(sum(e["victoria_test"] for e in ejecuciones)),
            "lava_test": int(sum(e["lava_test"] for e in ejecuciones))}
    claves = [m for m, _, _ in MEDIDAS] + ["muertes_1_20000"]
    for clave in claves:
        valores = [e[clave] for e in ejecuciones]
        if all(v is None for v in valores):
            fila[clave] = None                          # no aplica (sin lava mortal)
            continue
        alcanzados = [v for v in valores if v is not None]
        fila[clave] = estadisticas(alcanzados) if alcanzados else None
        fila[clave + "_sin_valor"] = len(valores) - len(alcanzados)   # semillas sin umbral (solo episodio_umbral)
    return fila


def conclusion(media_a, std_a, media_b, std_b):
    diferencia = media_a - media_b
    mayor = max(std_a, std_b)
    # caso límite (Paso 30): medias iguales y las dos desviaciones 0 -> no se afirma diferencia
    if diferencia == 0 and mayor == 0:
        return diferencia, mayor, "no se afirma diferencia"
    return diferencia, mayor, "no se afirma diferencia" if abs(diferencia) < mayor else "diferencia"


def comparaciones(filas):
    por_clave = {(f["caso"], f["metodo"]): f for f in filas}
    lava = {c[0]: c[3] for c in CASOS}
    salida = []
    for a, b in PARES_CASOS:
        for metodo in METODOS:
            fa, fb = por_clave[(a, metodo)], por_clave[(b, metodo)]
            for clave, nombre, solo_lava in MEDIDAS:
                c = {"par": "%d vs %d" % (a, b), "caso_a": a, "caso_b": b, "metodo": metodo, "medida": clave,
                     "nombre_medida": nombre, "media_a": None, "media_b": None, "diferencia": None,
                     "mayor_desviacion": None}
                if solo_lava and not (lava[a] and lava[b]):
                    c["conclusion"] = "no aplica"
                elif fa.get(clave + "_sin_valor", 0) or fb.get(clave + "_sin_valor", 0):
                    k = fa.get(clave + "_sin_valor", 0) + fb.get(clave + "_sin_valor", 0)
                    c["conclusion"] = "no comparable (%d %s sin umbral)" % (k, "semilla" if k == 1 else "semillas")
                else:
                    c["media_a"], c["media_b"] = fa[clave]["media"], fb[clave]["media"]
                    c["diferencia"], c["mayor_desviacion"], c["conclusion"] = conclusion(
                        fa[clave]["media"], fa[clave]["std"], fb[clave]["media"], fb[clave]["std"])
                salida.append(c)
    return salida


def celda(fila, clave, decimales):
    e = fila[clave]
    if e is None:
        return "no aplica"
    plantilla = "%." + str(decimales) + "f ± %." + str(decimales) + "f [%s-%s]"
    texto = plantilla % (e["media"], e["std"], formato(round(e["min"], decimales)), formato(round(e["max"], decimales)))
    if clave == "episodio_umbral":
        texto += " (alcanzan %d/%d)" % (fila["n_semillas"] - fila[clave + "_sin_valor"], fila["n_semillas"])
    return texto


CABECERA_CASOS = ["Caso", "Método", "Victorias en test", "Acaba en lava en test", "Pasos en test",
                  "Puntos en test", "Episodio al 80 % de victorias", "Victorias episodios 15001-20000",
                  "Muertes en lava episodios 1-20000", "Muertes en lava episodios 1-5000",
                  "Muertes en lava episodios 15001-20000"]
CABECERA_PARES = ["Par", "Método", "Medida", "Media caso A", "Media caso B", "Diferencia (A - B)",
                  "Mayor desviación", "Conclusión"]


def celdas_caso(f):
    n = f["n_semillas"]
    return ["%d" % f["caso"], NOMBRES[f["metodo"]], "%d/%d" % (f["victorias_test"], n),
            "%d/%d" % (f["lava_test"], n), celda(f, "pasos_test", 2), celda(f, "puntos_test", 2),
            celda(f, "episodio_umbral", 1), celda(f, "victorias_15001_20000", 3),
            celda(f, "muertes_1_20000", 3), celda(f, "muertes_1_5000", 3), celda(f, "muertes_15001_20000", 3)]


def numero(x):
    return "-" if x is None else "%.3f" % x


def celdas_par(c):
    return [c["par"], NOMBRES[c["metodo"]], c["nombre_medida"], numero(c["media_a"]), numero(c["media_b"]),
            numero(c["diferencia"]), numero(c["mayor_desviacion"]), c["conclusion"]]


def escribir_tabla_md(filas, comps, nombre):
    lineas = ["Tabla 1. Resumen por caso y método (media ± desviación [mín-máx] entre 10 semillas)", ""]
    lineas += lineas_tabla_md(CABECERA_CASOS, [celdas_caso(f) for f in filas])
    lineas += ["", "Tabla 2. Comparación por pares de casos (regla fijada antes de ver resultados)", ""]
    lineas += lineas_tabla_md(CABECERA_PARES, [celdas_par(c) for c in comps])
    lineas += ["", "Notas:"]
    lineas += ["- Caso %d: %s (results/%s)." % (n, desc, sub.replace(os.sep, "/") + "/" if sub else "")
               for n, desc, sub, _, _ in CASOS]
    lineas += [
        "- Nivel 2, umbral 5 puntos, límite 50 pasos, 20000 episodios de entrenamiento, semillas 10-19, "
        "mismos hiperparámetros por método en los 4 casos.",
        "- Test: una partida voraz (ε = 0) por modelo; coincide con la media de rewards_test del JSON. "
        "Victoria = meta con puntos ≥ umbral (0/1 por semilla). Pasos y puntos cuentan los 10 modelos, "
        "acaben como acaben. La recompensa no se compara (con penalización por paso no es comparable).",
        "- Episodio al 80 %%: primer episodio con victorias ≥ %g en los últimos %d episodios "
        "(episodio_hasta_umbral de analisis_final.py)." % (UMBRAL_EXITO, VENTANA),
        "- Victorias y muertes del entrenamiento: proporción de episodios del tramo por semilla. Se miden con "
        "exploración (epsilon). Las muertes 1-20000 son solo descriptivas.",
        "- Regla: si |diferencia de medias| < mayor de las dos desviaciones (ddof = %d), no se afirma diferencia. "
        "Si las medias son iguales y las dos desviaciones son 0, tampoco. Muertes: solo en el par 2 vs 4 "
        "(no aplica en los demás). Si alguna semilla no alcanza el 80 %%, no comparable." % DDOF,
    ]
    with open(nombre, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


def imprimir_tablas(filas, comps):
    print("\nTabla 1. Resumen por caso y método (media ± desv. [mín-máx], ddof=%d)" % DDOF)
    for f in filas:
        print("Caso %d - %s" % (f["caso"], NOMBRES[f["metodo"]]))
        for cabecera, texto in zip(CABECERA_CASOS[2:], celdas_caso(f)[2:]):
            print("   %-38s %s" % (cabecera, texto))
    print("\nTabla 2. Comparación por pares de casos")
    plantilla = "%-7s %-15s %-38s %-9s %-9s %-9s %-9s %s"
    print(plantilla % ("Par", "Método", "Medida", "Media A", "Media B", "Dif. A-B", "Mayor std", "Conclusión"))
    for c in comps:
        print(plantilla % tuple(celdas_par(c)))


if __name__ == "__main__":
    inicio = time.time()
    todos = []
    for caso in CASOS:
        for metodo in METODOS:
            for nombre_json, d in cargar_caso(caso, metodo):
                todos.append((caso, metodo, nombre_json, d))
    comprobar_iguales(todos)
    print("Comprobación OK: 4 casos x 3 métodos x 10 JSON (semillas 10-19), interruptores correctos, "
          "subcarpetas correctas, modelos presentes, mismos params por método y mismo entorno salvo los "
          "interruptores, 20000 episodios de entrenamiento y 100 de test.")

    ejecuciones = [analizar_ejecucion(caso, metodo, nombre_json, d) for caso, metodo, nombre_json, d in todos]
    lava_mortal = {c[0]: c[3] for c in CASOS}
    fallos = [e for e in ejecuciones if not (e["coincide_con_test"] and e["test_todas_iguales"])
              or (e["lava_test"] and not lava_mortal[e["caso"]]) or (e["lava_test"] and e["victoria_test"])]
    if fallos:
        print("ERROR: estas ejecuciones no pasan la comprobación:")
        for e in fallos:
            print(e["caso"], e["metodo"], e["semilla"], "| partida:", e["recompensa_test"], "| media test:",
                  e["media_rewards_test"], "| test todas iguales:", e["test_todas_iguales"],
                  "| lava:", e["lava_test"], "| victoria:", e["victoria_test"])
        sys.exit(1)
    print("Comprobación OK: las %d partidas voraces coinciden con la media de rewards_test de su JSON, "
          "las 100 partidas de test son iguales y no hay lava en los casos 1 y 3." % len(ejecuciones))

    filas = [resumen([e for e in ejecuciones if e["caso"] == caso[0] and e["metodo"] == metodo])
             for caso in CASOS for metodo in METODOS]
    comps = comparaciones(filas)
    imprimir_tablas(filas, comps)

    print("\nDetalle por ejecución")
    print("%-5s %-15s %-7s %-9s %-5s %-6s %-7s %-10s %-9s %-9s %-9s" % (
        "Caso", "Método", "Semilla", "Victoria", "Lava", "Pasos", "Puntos", "Ep. 80 %", "Vict.15k+",
        "Muer.1-5k", "Muer.15k+"))
    for e in ejecuciones:
        print("%-5d %-15s %-7d %-9d %-5d %-6d %-7s %-10s %-9.3f %-9s %-9s" % (
            e["caso"], e["metodo"], e["semilla"], e["victoria_test"], e["lava_test"], e["pasos_test"],
            formato(e["puntos_test"]), str(e["episodio_umbral"]), e["victorias_15001_20000"],
            numero(e["muertes_1_5000"]), numero(e["muertes_15001_20000"])))

    salida = {
        "criterios": {
            "casos": [{"caso": n, "descripcion": desc, "results": os.path.join("results", sub),
                       "models": os.path.join("models", sub), "lava_mortal": lm, "penalizacion_paso": p}
                      for n, desc, sub, lm, p in CASOS],
            "pares": ["%d vs %d" % p for p in PARES_CASOS],
            "medidas_comparadas": [m for m, _, _ in MEDIDAS],
            "partida": "una partida voraz (ε = 0) por modelo con jugar_partida_lava (analisis_lava.py)",
            "episodio_umbral": "primer episodio e (desde 1, e >= %d) con victorias en los últimos %d episodios "
                               ">= %g (episodio_hasta_umbral de analisis_final.py)" % (VENTANA, VENTANA, UMBRAL_EXITO),
            "muertes": "tramos 1-20000 (solo descriptivo), 1-5000 y 15001-20000; solo casos con lava mortal; "
                       "solo se comparan en el par 2 vs 4",
            "regla_comparacion": "si |diferencia de medias| < mayor de las dos desviaciones (ddof = %d), no se "
                                 "afirma diferencia; medias iguales con desviaciones 0: no se afirma diferencia" % DDOF,
            "sin_umbral": "si alguna semilla no alcanza el 80 %: no comparable (k semillas sin umbral)",
            "comprobacion": "|recompensa - media(rewards_test)| <= %g y las 100 partidas de test iguales" % TOLERANCIA,
        },
        "resumen": filas,
        "comparaciones": comps,
        "ejecuciones": ejecuciones,
    }
    nombre = os.path.join("results", "analisis_casos.json")
    with open(nombre, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    nombre_md = os.path.join("results", "tabla_casos.md")
    escribir_tabla_md(filas, comps, nombre_md)
    print("\nGuardado en", nombre, "y", nombre_md)
    print("Tiempo: %.1f s" % (time.time() - inicio))
