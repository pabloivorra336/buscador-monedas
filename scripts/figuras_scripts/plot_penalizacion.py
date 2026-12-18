# Figuras del estudio de penalización por paso (nivel 2, semillas 10-19)
# 1) figuras/penalizacion_resumen.png: victorias y pasos (un punto por semilla) frente a la penalización
# 2) figuras/penalizacion_rutas.png: partida voraz de la semilla 10 con penalización -0,5
#    (la de penalización 0 está en figuras/rutas_final.png)
import json
import os
import random

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from entorno.buscador_env import make_env
from scripts.entrenar_scripts.buscador_train import model_filename, AGENTES
from scripts.figuras_scripts.plot_policy import jugar_partida_voraz
from scripts.figuras_scripts.plot_rutas_final import dibujar_mapa, dibujar_ruta, monedas_cogidas, VALOR
from scripts.figuras_scripts.plot_final import COLORES
from scripts.figuras_scripts.analisis_penalizacion import PENALIZACIONES, METODOS, NOMBRES, cargar_json, formato

# Marcador distinto por método (junto con el color, se distinguen en blanco y negro)
MARCADORES = {"qlearning": "o", "sarsa": "s", "expected_sarsa": "^"}
DESPLAZAMIENTO_X = {"qlearning": -0.25, "sarsa": 0.0, "expected_sarsa": 0.25}
SEPARACION_SEMILLA = 0.015   # pequeño desplazamiento fijo por semilla (sin azar) para que no se tapen
SEMILLA_RUTAS = 10
PENALIZACIONES_RUTAS = [-0.5]


def etiqueta(p):
    # Coma decimal (memoria en español)
    return formato(p).replace(".", ",")


def plot_resumen():
    with open(os.path.join("results", "analisis_penalizacion.json"), "r", encoding="utf-8") as f:
        datos = json.load(f)
    resumen = datos["resumen"]
    ejecuciones = datos["ejecuciones"]

    plt.rcParams["font.size"] = 13   # fuentes más grandes (solo en este script)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    x_base = np.arange(len(PENALIZACIONES))   # eje x categórico
    for metodo in METODOS:
        # filas de este método, en el orden de PENALIZACIONES
        filas = [next(r for r in resumen if r["metodo"] == metodo and r["penalizacion"] == p)
                 for p in PENALIZACIONES]
        x = x_base + DESPLAZAMIENTO_X[metodo]

        # Panel 1: victorias (solo marcadores, sin líneas que unan penalizaciones)
        axes[0].plot(x, [r["victorias"] for r in filas], linestyle="none", marker=MARCADORES[metodo],
                     markersize=10, color=COLORES[metodo])

        # Panel 2: pasos de la partida voraz, un punto por semilla
        for i, p in enumerate(PENALIZACIONES):
            partidas = sorted([e for e in ejecuciones if e["metodo"] == metodo and e["penalizacion"] == p],
                              key=lambda e: e["semilla"])
            for k, e in enumerate(partidas):
                xs = x[i] + (k - (len(partidas) - 1) / 2) * SEPARACION_SEMILLA
                if e["final"] == "tiempo_agotado":
                    # tiempo agotado: x roja, para no confundirla con una victoria
                    axes[1].plot(xs, e["pasos"], linestyle="none", marker="x", markersize=10,
                                 markeredgewidth=2.5, color="red", zorder=3)
                else:
                    axes[1].plot(xs, e["pasos"], linestyle="none", marker=MARCADORES[metodo], markersize=8,
                                 color=COLORES[metodo], alpha=0.7)

    n = resumen[0]["n_semillas"]
    axes[0].set_ylabel("Victorias (de %d semillas)" % n)
    axes[0].set_ylim(-0.5, n + 0.5)
    axes[0].set_title("Victorias (meta con puntos ≥ umbral)")
    axes[1].set_ylabel("Pasos de la partida voraz")
    axes[1].axhline(50, color="gray", linewidth=1, linestyle="-.")
    axes[1].set_ylim(top=52)
    axes[1].set_title("Pasos de la partida voraz (un punto por semilla)")
    for ax in axes:
        ax.set_xticks(x_base, labels=[etiqueta(p) for p in PENALIZACIONES])
        ax.set_xlabel("Penalización por paso")
        ax.grid(axis="y", alpha=0.3)

    leyenda = [Line2D([], [], linestyle="none", marker=MARCADORES[m], markersize=10, color=COLORES[m],
                      label=NOMBRES[m]) for m in METODOS]
    leyenda += [Line2D([], [], linestyle="none", marker="x", markersize=10, markeredgewidth=2.5, color="red",
                       label="Tiempo agotado (50 pasos)"),
                Line2D([], [], color="gray", linewidth=1, linestyle="-.", label="Límite de 50 pasos")]
    fig.legend(handles=leyenda, loc="lower center", ncol=5,
               title="Método (%d semillas cada uno, una partida voraz por semilla)" % n)
    fig.suptitle("Efecto de la penalización por paso (nivel 2, semillas 10-19)")
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))

    os.makedirs("figuras", exist_ok=True)
    nombre = os.path.join("figuras", "penalizacion_resumen.png")
    fig.savefig(nombre, dpi=150)
    plt.close(fig)
    print("Figura guardada en", nombre)


def jugar(p, metodo, semilla):
    # Igual que analizar_ejecucion de analisis_penalizacion.py, pero devuelve la ruta
    nombre_json, d = cargar_json(p, metodo, semilla)
    config = d["config"]
    seed = config["semilla"]
    random.seed(seed)
    np.random.seed(seed)
    environment = make_env(params=config["entorno"])
    agente = AGENTES[metodo](environment=environment, params=config["params"])
    agente.read_model(filename=model_filename(config))
    posiciones, acciones, total_reward, puntos, terminated = jugar_partida_voraz(agente, environment, seed)
    environment.close()
    if terminated and puntos >= config["entorno"]["umbral_puntos"]:
        final = "victoria"
    elif terminated:
        final = "meta sin umbral"
    else:
        final = "TIEMPO AGOTADO"
    return posiciones, acciones, total_reward, puntos, final


def plot_rutas():
    partidas = {}
    for p in PENALIZACIONES_RUTAS:
        for metodo in METODOS:
            partidas[(p, metodo)] = jugar(p, metodo, SEMILLA_RUTAS)
            posiciones, acciones, total_reward, puntos, final = partidas[(p, metodo)]
            print("Penalización", etiqueta(p), "|", metodo, "| Pasos:", len(acciones),
                  "| Recompensa total: %.2f" % total_reward, "| Puntos:", puntos, "|", final)

    # misma escala de color (número de paso) en los tres paneles
    max_pasos = max(len(partida[1]) for partida in partidas.values())
    norm = plt.Normalize(vmin=1, vmax=max_pasos)
    cmap = plt.get_cmap("viridis")

    fig, axes = plt.subplots(len(PENALIZACIONES_RUTAS), 3, figsize=(13, 12.5), squeeze=False)
    # márgenes a mano: hueco para títulos de 4 líneas, la barra de color y la leyenda
    fig.subplots_adjust(left=0.06, right=0.84, top=0.80, bottom=0.12, wspace=0.35)
    for i, p in enumerate(PENALIZACIONES_RUTAS):
        for j, metodo in enumerate(METODOS):
            ax = axes[i, j]
            posiciones, acciones, total_reward, puntos, final = partidas[(p, metodo)]
            dibujar_mapa(ax)
            dibujar_ruta(ax, posiciones, cmap, norm)
            for fila, col in monedas_cogidas(posiciones):
                # círculo rojo alrededor de la moneda cogida
                ax.plot(col + 0.5, fila + 0.5, "o", markersize=16, markerfacecolor="none",
                        markeredgecolor="red", markeredgewidth=2)
            agotado = final == "TIEMPO AGOTADO"
            ax.set_title(metodo + "\nrecompensa " +
                         etiqueta(round(total_reward, 2)) + "\n" + str(len(acciones)) + " pasos, puntos " +
                         formato(puntos) + "\n" + final, fontsize=13,
                         color="red" if agotado else "black", fontweight="bold" if agotado else "normal")
    fig.suptitle("Partida voraz (ε = 0) de cada método, nivel 2, semilla " + str(SEMILLA_RUTAS) +
                 ", penalización -0,5\n(la de penalización 0 está en figuras/rutas_final.png)", fontsize=15)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, cax=fig.add_axes([0.87, 0.25, 0.02, 0.45]), label="Paso")

    leyenda = [Patch(facecolor="black", label="Lava"),
               Line2D([], [], marker="o", linestyle="none", markersize=10, markerfacecolor="none",
                      markeredgecolor="red", markeredgewidth=2, label="Moneda cogida"),
               Line2D([], [], marker="x", linestyle="none", color="gray", label="Choque (no se mueve)"),
               Line2D([], [], linestyle="none", label="I salida · M meta"),
               Line2D([], [], linestyle="none", label="O oro (%+g) · C cobre (%+g) · V envenenada (%+g)"
                      % (VALOR["O"], VALOR["C"], VALOR["V"]))]
    fig.legend(handles=leyenda, loc="lower center", ncol=3, fontsize=12)

    os.makedirs("figuras", exist_ok=True)
    nombre = os.path.join("figuras", "penalizacion_rutas.png")
    fig.savefig(nombre, dpi=150)
    plt.close(fig)
    print("Figura guardada en", nombre)


if __name__ == "__main__":
    plot_resumen()
    plot_rutas()
