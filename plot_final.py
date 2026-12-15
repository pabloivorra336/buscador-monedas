# Figuras del experimento final (nivel 2, semillas 10-19)
# Solo usa los 30 JSON results/train_*_nivel2_semilla1[0-9]_*.json
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

VENTANA = 100   # episodios de la media móvil
METODOS = ["qlearning", "sarsa", "expected_sarsa"]
NOMBRES = {"qlearning": "Q-learning", "sarsa": "SARSA", "expected_sarsa": "Expected SARSA"}
# Colores y estilos de línea distintos para que se distingan también en blanco y negro
COLORES = {"qlearning": "#0072B2", "sarsa": "#D55E00", "expected_sarsa": "#009E73"}
ESTILOS = {"qlearning": "-", "sarsa": "--", "expected_sarsa": ":"}
HUMANO = 15    # mejor partida humana
MAXIMO = 19    # máximo conocido


def media_movil(datos, ventana):
    # Media de los últimos 'ventana' episodios (sin rellenar el principio)
    return np.convolve(datos, np.ones(ventana) / ventana, mode="valid")


def leer_resultados():
    # Devuelve {metodo: [json_semilla10, ..., json_semilla19]}
    resultados = {}
    for metodo in METODOS:
        patron = os.path.join("results", "train_" + metodo + "_nivel2_semilla1[0-9]_*.json")
        archivos = sorted(glob.glob(patron))
        resultados[metodo] = []
        for archivo in archivos:
            with open(archivo, "r", encoding="utf-8") as f:
                resultados[metodo].append(json.load(f))
    return resultados


def curvas(resultados, clave):
    # Media móvil por semilla y luego media y desviación entre semillas
    salida = {}
    for metodo in METODOS:
        por_semilla = np.array([media_movil(np.array(r[clave], dtype=float), VENTANA)
                                for r in resultados[metodo]])
        salida[metodo] = (np.mean(por_semilla, axis=0), np.std(por_semilla, axis=0))
    return salida


def figura_curvas(resultados):
    medias = curvas(resultados, "rewards_train")
    # Referencias: media de las partidas del aleatorio y del heurístico de todos los JSON
    todos = [r for metodo in METODOS for r in resultados[metodo]]
    aleatorio = np.mean([x for r in todos for x in r["rewards_aleatorio"]])
    heuristico = np.mean([x for r in todos for x in r["rewards_heuristico"]])

    plt.figure(figsize=(10, 6))
    for metodo in METODOS:
        media, desv = medias[metodo]
        x = np.arange(VENTANA, VENTANA + len(media))
        plt.plot(x, media, ESTILOS[metodo], color=COLORES[metodo], label=NOMBRES[metodo])
        plt.fill_between(x, media - desv, media + desv, color=COLORES[metodo], alpha=0.12)
    plt.axhline(aleatorio, color="gray", linestyle="-.", label="Aleatorio (%.1f)" % aleatorio)
    plt.axhline(heuristico, color="black", linestyle="-.", label="Heurístico (%.1f)" % heuristico)
    plt.axhline(HUMANO, color="purple", linestyle=(0, (1, 1)),
                label="Referencia: mejor partida humana (%d)" % HUMANO)
    plt.axhline(MAXIMO, color="red", linestyle=(0, (5, 1)),
                label="Referencia: máximo conocido (%d)" % MAXIMO)
    plt.title("Curvas de aprendizaje, nivel 2 (media ± desviación, 10 semillas (10-19))")
    plt.xlabel("Episodios de entrenamiento")
    plt.ylabel("Recompensa de entrenamiento (media móvil de %d episodios)" % VENTANA)
    # Leyenda en el hueco libre: a la derecha, justo encima de la línea del aleatorio
    plt.legend(title="10 semillas (10-19)", loc="lower right", bbox_to_anchor=(1, 0.195))
    plt.grid(alpha=0.3)
    plt.tight_layout()
    ruta = os.path.join("figuras", "curvas_final.png")
    plt.savefig(ruta, dpi=150)
    plt.close()
    print("Guardada:", ruta)
    print("Aleatorio = %.3f, heurístico = %.3f" % (aleatorio, heuristico))


def figura_tasa_exito(resultados):
    medias = curvas(resultados, "victorias_train")

    plt.figure(figsize=(10, 6))
    for metodo in METODOS:
        media, _ = medias[metodo]
        x = np.arange(VENTANA, VENTANA + len(media))
        plt.plot(x, media, ESTILOS[metodo], color=COLORES[metodo], label=NOMBRES[metodo])
    plt.axhline(0.8, color="black", linestyle="--", label="umbral 80 %")
    plt.title("Tasa de éxito en entrenamiento, nivel 2 (media de 10 semillas (10-19))")
    plt.xlabel("Episodios de entrenamiento")
    plt.ylabel("Tasa de éxito (fracción de victorias, ventana de %d episodios)" % VENTANA)
    plt.ylim(0, 1)
    plt.legend(title="10 semillas (10-19)", loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    ruta = os.path.join("figuras", "tasa_exito_final.png")
    plt.savefig(ruta, dpi=150)
    plt.close()
    print("Guardada:", ruta)


if __name__ == "__main__":
    resultados = leer_resultados()
    for metodo in METODOS:
        print(metodo, len(resultados[metodo]), "archivos")
    figura_curvas(resultados)
    figura_tasa_exito(resultados)
