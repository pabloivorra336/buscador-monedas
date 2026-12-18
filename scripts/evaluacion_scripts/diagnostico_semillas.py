import glob
import json
import os
import random
import sys
import time

import numpy as np

from entorno.buscador_env import make_env
from entorno.mapa import MAPA
from scripts.entrenar_scripts.buscador_train import model_filename, AGENTES
from scripts.figuras_scripts.analisis_final import cargar_resultados, episodio_hasta_umbral, VENTANA, UMBRAL_EXITO
from scripts.figuras_scripts.analisis_lava import jugar_partida_lava, proporcion_tramo, cargar_resultados_lava, TOLERANCIA
from scripts.figuras_scripts.plot_policy import jugar_partida_voraz

# Diagnóstico de dos ejecuciones raras de Expected SARSA.
# Caso A: semilla 16, sin lava ni penalización (results/ y models/ raíz).
# Caso B: semilla 12, lava mortal sin penalización (results/lava/ y models/lava/).
# Solo lee JSON y .pkl; no entrena ni dibuja nada. Medidas fijadas antes de ver resultados.

METODO = "expected_sarsa"
SEMILLA_A = 16
SEMILLA_B = 12
SEMILLA_B_COMPARAR = 10
SEMILLAS = list(range(10, 20))
TOTAL_EPISODIOS = 20000
TRAMO = 500                 # episodios por tramo (A1 y B1)
EPISODIO_UMBRAL_B = 11748   # dato a comprobar (analisis_lava.py)
VENTANA_B2 = 1000           # episodios antes y después del umbral (B2)
FINALES = ["meta_con_umbral", "meta_sin_umbral", "lava", "tiempo_agotado"]
FLECHA = {0: "<", 1: "^", 2: ">", 3: "v"}
SALIDA = os.path.join("results", "diagnostico_semillas.json")


def parar(mensaje):
    # Si una comprobación falla, el script para sin guardar nada
    print("ERROR:", mensaje)
    sys.exit(1)


def buscar(resultados, semilla):
    # resultados: lista de (nombre_json, d); devuelve el de esa semilla
    encontrados = [(n, d) for n, d in resultados if d["config"]["semilla"] == semilla]
    if len(encontrados) != 1:
        parar("se esperaba un JSON con la semilla %d y hay %d" % (semilla, len(encontrados)))
    return encontrados[0]


def cargar_caso1():
    # Los 10 JSON de Expected SARSA del experimento final (results/ raíz)
    patron = os.path.join("results", "train_" + METODO + "_nivel2_semilla1[0-9]_*.json")
    nombres = sorted(glob.glob(patron))
    resultados = list(zip(nombres, cargar_resultados(METODO)))
    if sorted(d["config"]["semilla"] for _, d in resultados) != SEMILLAS:
        parar("los JSON del caso 1 no son las semillas 10-19 una vez cada una")
    for nombre, d in resultados:
        config = d["config"]
        if config["agente"] != METODO or config.get("subcarpeta", "") != "" \
                or config["entorno"].get("lava_mortal", False) or config["entorno"]["penalizacion_paso"] != 0 \
                or len(d["victorias_train"]) != TOTAL_EPISODIOS:
            parar("configuración inesperada en " + nombre)
    return resultados


def clase_final(lava, victoria, terminated):
    # Cómo acaba una partida (primero la lava, que también da terminated)
    if lava:
        return "lava"
    if victoria:
        return "meta_con_umbral"
    if terminated:
        return "meta_sin_umbral"
    return "tiempo_agotado"


def mapa_texto(posiciones, acciones):
    # Mapa con la última acción tomada en cada casilla visitada; el resto, la letra del mapa
    filas = [list(f) for f in MAPA]
    for (fila, col), accion in zip(posiciones[:-1], acciones):
        filas[fila][col] = FLECHA[accion]
    return ["%2d %s" % (i, "".join(f)) for i, f in enumerate(filas)]


def partida(nombre_json, d):
    """
    Partida voraz del modelo de un JSON, con comprobaciones.
    Devuelve el resumen de la partida, el agente, la copia de la tabla y el entorno.
    """
    config = d["config"]
    seed = config["semilla"]
    modelo = model_filename(config)
    if not os.path.exists(modelo):
        parar("no existe " + modelo)
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params=config["entorno"])
    agente = AGENTES[config["agente"]](environment=environment, params=config["params"])
    agente.read_model(filename=modelo)
    # Copia sin defaultdict, antes de jugar: jugar lee q_table[clave] y crearía claves nuevas
    tabla = dict(agente.q_table)

    pasos, recompensa, puntos, terminated, lava, victoria = jugar_partida_lava(agente, environment, seed)
    posiciones, acciones, recompensa2, puntos2, _ = jugar_partida_voraz(agente, environment, seed)
    environment.close()

    # COMPROBACIONES
    rewards_test = np.array(d["rewards_test"], dtype=float)
    media_test = float(np.mean(rewards_test))
    if not np.all(np.abs(rewards_test - rewards_test[0]) <= TOLERANCIA):
        parar("%s: las rewards_test no son todas iguales" % nombre_json)
    if abs(recompensa - media_test) > TOLERANCIA:
        parar("%s: partida %g y media de rewards_test %g" % (nombre_json, recompensa, media_test))
    if abs(recompensa - recompensa2) > TOLERANCIA or puntos != puntos2 or len(acciones) != pasos:
        parar("%s: jugar_partida_lava y jugar_partida_voraz no coinciden" % nombre_json)
    final = clase_final(lava, victoria, terminated)
    if final in ["meta_con_umbral", "meta_sin_umbral"] and \
            (final == "meta_con_umbral") != (puntos >= config["entorno"]["umbral_puntos"]):
        parar("%s: info['victoria'] no cuadra con los puntos" % nombre_json)

    resumen = {"semilla": seed, "json": nombre_json, "modelo": modelo, "pasos": int(pasos),
               "puntos": float(puntos), "recompensa": float(recompensa), "final": final,
               "media_rewards_test": media_test, "coincide_con_test": True,
               "posiciones": [list(p) for p in posiciones], "acciones": [int(a) for a in acciones]}
    return resumen, agente, tabla, config


def estados_partida(agente, config, seed, acciones):
    """
    Repite las acciones en un entorno nuevo para obtener la clave de estado de cada paso.
    Devuelve las claves (antes de cada acción), las posiciones y la recompensa total.
    """
    environment = make_env(params=config["entorno"])
    obs, info = environment.reset(seed=seed)
    claves = []
    posiciones = [(int(obs[0]), int(obs[1]))]
    total = 0
    for accion in acciones:
        claves.append(agente.clave_estado(obs))
        obs, reward, terminated, truncated, info = environment.step(accion)
        total += reward
        posiciones.append((int(obs[0]), int(obs[1])))
    environment.close()
    return claves, posiciones, total


def tramos_a(d):
    # A1: victorias y recompensa media por tramos de 500 episodios
    salida = []
    for inicio in range(1, TOTAL_EPISODIOS + 1, TRAMO):
        fin = inicio + TRAMO - 1
        salida.append({"inicio": inicio, "fin": fin,
                       "victorias": proporcion_tramo(d["victorias_train"], inicio, fin),
                       "recompensa_media": float(np.mean(d["rewards_train"][inicio - 1:fin]))})
    return salida


def clases_entrenamiento(d):
    """
    B1: clase de final de cada episodio de entrenamiento (solo con penalización 0).
    lava si lava_train; victoria si victorias_train; si no, recompensa - puntos:
    -10 tiempo agotado, -5 meta sin umbral.
    Devuelve las clases y cuántos episodios difieren de la regla «pasos = 50 sin lava ni victoria».
    """
    limite = d["config"]["entorno"]["limite_pasos"]
    clases = []
    diferencias = 0
    for r, p, n, lava, vict in zip(d["rewards_train"], d["puntos_train"], d["pasos_train"],
                                   d["lava_train"], d["victorias_train"]):
        resto = r - p
        if lava:
            clase = "lava"
            esperado = -10
        elif vict:
            clase = "meta_con_umbral"
            esperado = 10
        elif abs(resto + 10) <= TOLERANCIA:
            clase = "tiempo_agotado"
            esperado = -10
        elif abs(resto + 5) <= TOLERANCIA:
            clase = "meta_sin_umbral"
            esperado = -5
        else:
            parar("episodio con recompensa - puntos = %g sin clase" % resto)
        if abs(resto - esperado) > TOLERANCIA:
            parar("episodio %s con recompensa - puntos = %g" % (clase, resto))
        if clase == "tiempo_agotado" and n != limite:
            parar("tiempo agotado con %d pasos" % n)
        regla_tiempo = (n == limite and not lava and not vict)
        if regla_tiempo != (clase == "tiempo_agotado"):
            diferencias += 1
        clases.append(clase)
    return clases, diferencias


def proporciones(clases):
    clases = np.array(clases)
    return {f: float(np.mean(clases == f)) for f in FINALES}


def resumen_ventana(d, clases, inicio, fin):
    # B2: episodios inicio..fin (contando desde 1, ambos incluidos)
    salida = {"inicio": inicio, "fin": fin,
              "pasos_medios": float(np.mean(d["pasos_train"][inicio - 1:fin])),
              "recompensa_media": float(np.mean(d["rewards_train"][inicio - 1:fin]))}
    salida.update(proporciones(clases[inicio - 1:fin]))
    return salida


def imprimir_ruta(resumen):
    print("Pasos: %d | Puntos: %g | Recompensa: %g | Final: %s | Media rewards_test: %g" % (
        resumen["pasos"], resumen["puntos"], resumen["recompensa"], resumen["final"],
        resumen["media_rewards_test"]))
    lista = ["(%d,%d)%s" % (f, c, FLECHA[a]) for (f, c), a in zip(resumen["posiciones"], resumen["acciones"])]
    print("Ruta (casilla y acción):", " ".join(lista), "-> final", tuple(resumen["posiciones"][-1]))
    for linea in resumen["mapa_texto"]:
        print("   ", linea)


if __name__ == "__main__":
    t0 = time.time()
    if os.path.exists(SALIDA):
        print("Ya existe", SALIDA, "; no se sobrescribe.")
        sys.exit(0)

    # ---------------- CASO A ----------------
    caso1 = cargar_caso1()
    nombre_a, d_a = buscar(caso1, SEMILLA_A)
    print("Caso A:", nombre_a)

    # A1
    tramos = tramos_a(d_a)
    episodio_a = episodio_hasta_umbral(d_a["victorias_train"])
    mejor = max(tramos, key=lambda t: t["victorias"])
    print("\nA1) Entrenamiento por tramos de %d episodios" % TRAMO)
    print("%-13s %-10s %-10s" % ("Episodios", "Victorias", "Recompensa"))
    for t in tramos:
        print("%-13s %-10.3f %-10.3f" % ("%d-%d" % (t["inicio"], t["fin"]), t["victorias"], t["recompensa_media"]))
    print("Episodio hasta el umbral (>= %g en ventana de %d):" % (UMBRAL_EXITO, VENTANA), episodio_a)
    print("Criterio:", "llegó al 80 % y lo perdió" if episodio_a is not None else "nunca llegó al 80 %")
    print("Tramo con más victorias: %d-%d (%.3f)" % (mejor["inicio"], mejor["fin"], mejor["victorias"]))

    # A2
    ruta_a, agente_a, tabla_a, config_a = partida(nombre_a, d_a)
    ruta_a["mapa_texto"] = mapa_texto([tuple(p) for p in ruta_a["posiciones"]], ruta_a["acciones"])
    claves, posiciones_rep, total_rep = estados_partida(agente_a, config_a, SEMILLA_A, ruta_a["acciones"])
    if [list(p) for p in posiciones_rep] != ruta_a["posiciones"] or abs(total_rep - ruta_a["recompensa"]) > TOLERANCIA:
        parar("la repetición de las acciones de A no da la misma ruta")
    casillas = {}
    for p in ruta_a["posiciones"]:
        casillas[tuple(p)] = casillas.get(tuple(p), 0) + 1
    repetidas = {"%d,%d" % c: n for c, n in casillas.items() if n > 1}
    primer_bucle = None
    vistos = {}
    for i, clave in enumerate(claves):
        if clave in vistos:
            primer_bucle = {"paso": i + 1, "repite_paso": vistos[clave] + 1, "estado": list(clave)}
            break
        vistos[clave] = i
    ruta_a["casillas_repetidas"] = repetidas
    ruta_a["bucle"] = primer_bucle
    print("\nA2) Partida voraz del caso A")
    imprimir_ruta(ruta_a)
    print("Casillas repetidas (casilla: veces):", repetidas if repetidas else "ninguna")
    print("Bucle (mismo estado completo repetido):", primer_bucle if primer_bucle else "no")

    # A3 (con la copia de la tabla hecha antes de jugar)
    no_en_tabla = 0
    todos_iguales = 0
    empate_maximo = 0
    detalle_a3 = []
    for i, (clave, accion) in enumerate(zip(claves, ruta_a["acciones"])):
        esta = clave in tabla_a
        valores = tabla_a[clave] if esta else np.zeros(agente_a.action_size)
        iguales = bool(np.all(valores == valores[0]))
        empate = bool(np.sum(valores == np.max(valores)) >= 2)
        if int(np.argmax(valores)) != accion:
            parar("A3: la acción del paso %d no es la de argmax en la tabla" % (i + 1))
        no_en_tabla += int(not esta)
        todos_iguales += int(esta and iguales)
        empate_maximo += int(esta and empate)
        detalle_a3.append({"paso": i + 1, "estado": list(clave), "en_tabla": esta,
                           "q": [float(v) for v in valores] if esta else None,
                           "todos_iguales": iguales if esta else None, "empate_maximo": empate if esta else None})
    a3 = {"pasos": len(claves), "no_en_tabla": no_en_tabla, "en_tabla_todos_iguales": todos_iguales,
          "en_tabla_empate_maximo": empate_maximo, "detalle": detalle_a3}
    print("\nA3) Pasos: %d | estados que no están en la tabla: %d | en la tabla con los 4 Q iguales: %d | "
          "en la tabla con empate en el máximo: %d" % (len(claves), no_en_tabla, todos_iguales, empate_maximo))
    for x in detalle_a3:
        q = "no está" if x["q"] is None else "[" + ", ".join("%.4f" % v for v in x["q"]) + "]"
        print("   paso %2d estado %s Q %s%s" % (x["paso"], tuple(x["estado"]), q,
                                                 " EMPATE-MAX" if x["empate_maximo"] else ""))

    # A4
    a4 = []
    print("\nA4) Ruta voraz de las 10 semillas de Expected SARSA (caso 1)")
    print("%-8s %-6s %-7s %-11s %-16s" % ("Semilla", "Pasos", "Puntos", "Recompensa", "Final"))
    for nombre, d in caso1:
        r, _, _, _ = partida(nombre, d)
        a4.append({k: r[k] for k in ["semilla", "pasos", "puntos", "recompensa", "final", "coincide_con_test"]})
        print("%-8s %-6d %-7g %-11g %-16s" % (str(r["semilla"]) + (" <-A" if r["semilla"] == SEMILLA_A else ""),
                                               r["pasos"], r["puntos"], r["recompensa"], r["final"]))

    # ---------------- CASO B ----------------
    lava = cargar_resultados_lava(METODO)
    nombre_b, d_b = buscar(lava, SEMILLA_B)
    nombre_b10, d_b10 = buscar(lava, SEMILLA_B_COMPARAR)
    print("\nCaso B:", nombre_b)

    # B1
    clases, diferencias = clases_entrenamiento(d_b)
    tramos_b = []
    print("\nB1) Entrenamiento por tramos de %d episodios (proporción de cada final)" % TRAMO)
    print("%-13s %-8s %-9s %-8s %-9s" % ("Episodios", "Lava", "Victoria", "Tiempo", "Meta-umb"))
    for inicio in range(1, TOTAL_EPISODIOS + 1, TRAMO):
        fin = inicio + TRAMO - 1
        t = {"inicio": inicio, "fin": fin}
        t.update(proporciones(clases[inicio - 1:fin]))
        if abs(sum(t[f] for f in FINALES) - 1) > TOLERANCIA:
            parar("B1: las proporciones del tramo %d-%d no suman 1" % (inicio, fin))
        tramos_b.append(t)
        print("%-13s %-8.3f %-9.3f %-8.3f %-9.3f" % ("%d-%d" % (inicio, fin), t["lava"], t["meta_con_umbral"],
                                                    t["tiempo_agotado"], t["meta_sin_umbral"]))
    print("Episodios en que la clase por recompensa difiere de la regla «pasos = 50 sin lava ni victoria»:",
          diferencias)

    # B2
    episodio_b = episodio_hasta_umbral(d_b["victorias_train"])
    if episodio_b != EPISODIO_UMBRAL_B:
        parar("B2: el episodio hasta el umbral es %s y no %d" % (episodio_b, EPISODIO_UMBRAL_B))
    antes = resumen_ventana(d_b, clases, episodio_b - VENTANA_B2, episodio_b - 1)
    despues = resumen_ventana(d_b, clases, episodio_b, episodio_b + VENTANA_B2 - 1)
    print("\nB2) Alrededor del episodio %d (comprobado con episodio_hasta_umbral)" % episodio_b)
    print("%-13s %-7s %-11s %-8s %-9s %-8s %-9s" % ("Episodios", "Pasos", "Recompensa", "Lava", "Victoria",
                                                    "Tiempo", "Meta-umb"))
    for v in [antes, despues]:
        print("%-13s %-7.2f %-11.3f %-8.3f %-9.3f %-8.3f %-9.3f" % (
            "%d-%d" % (v["inicio"], v["fin"]), v["pasos_medios"], v["recompensa_media"], v["lava"],
            v["meta_con_umbral"], v["tiempo_agotado"], v["meta_sin_umbral"]))

    # B3
    ruta_b, _, _, _ = partida(nombre_b, d_b)
    ruta_b10, _, _, _ = partida(nombre_b10, d_b10)
    for r in [ruta_b, ruta_b10]:
        r["mapa_texto"] = mapa_texto([tuple(p) for p in r["posiciones"]], r["acciones"])
    solo_12 = sorted(set(map(tuple, ruta_b["posiciones"])) - set(map(tuple, ruta_b10["posiciones"])))
    solo_10 = sorted(set(map(tuple, ruta_b10["posiciones"])) - set(map(tuple, ruta_b["posiciones"])))
    print("\nB3) Ruta voraz final, semilla %d con lava" % SEMILLA_B)
    imprimir_ruta(ruta_b)
    print("\nB3) Ruta voraz final, semilla %d con lava" % SEMILLA_B_COMPARAR)
    imprimir_ruta(ruta_b10)
    print("\nCasillas solo en la ruta de la semilla %d:" % SEMILLA_B, solo_12)
    print("Casillas solo en la ruta de la semilla %d:" % SEMILLA_B_COMPARAR, solo_10)

    salida = {
        "criterios": {
            "tramo": TRAMO,
            "umbral": "episodio_hasta_umbral de analisis_final.py (>= %g en ventana de %d)" % (UMBRAL_EXITO, VENTANA),
            "comprobacion": "rewards_test todas iguales y |recompensa - media(rewards_test)| <= %g; "
                            "jugar_partida_lava y jugar_partida_voraz coinciden" % TOLERANCIA,
            "a3": "copia dict de la tabla justo después de read_model; 'clave in tabla' sin leer q_table[clave]",
            "b1": "lava si lava_train; victoria si victorias_train; si no, recompensa - puntos: "
                  "-10 tiempo agotado, -5 meta sin umbral",
            "b2": "antes: episodios e-%d..e-1; después: e..e+%d" % (VENTANA_B2, VENTANA_B2 - 1),
            "flechas_mapa": "última acción tomada en cada casilla visitada (< izquierda, ^ arriba, > derecha, v abajo)",
            "no_se_afirma": "nada sobre la tabla Q a mitad del entrenamiento ni sobre causas; solo descripción",
        },
        "caso_a": {"json": nombre_a, "a1_tramos": tramos, "a1_episodio_umbral": episodio_a,
                   "a1_tramo_max_victorias": mejor, "a2_partida": ruta_a, "a3": a3, "a4": a4},
        "caso_b": {"json": nombre_b, "b1_tramos": tramos_b, "b1_diferencias_regla_pasos": diferencias,
                   "b2_episodio_umbral": episodio_b, "b2_antes": antes, "b2_despues": despues,
                   "b3_semilla_%d" % SEMILLA_B: ruta_b, "b3_semilla_%d" % SEMILLA_B_COMPARAR: ruta_b10,
                   "b3_solo_%d" % SEMILLA_B: [list(c) for c in solo_12],
                   "b3_solo_%d" % SEMILLA_B_COMPARAR: [list(c) for c in solo_10]},
        "tiempo_s": time.time() - t0,
    }
    with open(SALIDA, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    print("\nComprobaciones OK. Guardado en", SALIDA, "| tiempo: %.1f s" % (time.time() - t0))
