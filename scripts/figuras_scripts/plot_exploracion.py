# Figura de la robustez con exploración en el test (Paso 32)
# Solo lee results/analisis_exploracion.json
import json
import os

import matplotlib.pyplot as plt

from scripts.figuras_scripts.plot_final import METODOS, NOMBRES, COLORES, ESTILOS

if __name__ == "__main__":
    with open(os.path.join("results", "analisis_exploracion.json"), "r", encoding="utf-8") as f:
        datos = json.load(f)
    casos = datos["criterios"]["casos"]
    partidas = datos["criterios"]["partidas_por_modelo_y_epsilon"]

    fig, ejes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, caso in zip(ejes.flat, casos):
        for metodo in METODOS:
            filas = sorted([r for r in datos["resumen"] if r["caso"] == caso["caso"] and r["metodo"] == metodo],
                           key=lambda r: r["epsilon"])
            x = [r["epsilon"] for r in filas]
            media = [r["victorias"]["media"] for r in filas]
            desv = [r["victorias"]["std"] for r in filas]
            n = filas[0]["n_semillas"]
            ax.errorbar(x, media, yerr=desv, fmt=ESTILOS[metodo], marker="o", color=COLORES[metodo],
                        capsize=3, label="%s (media ± desv., %d semillas)" % (NOMBRES[metodo], n))
        ax.set_title("Caso %d: %s" % (caso["caso"], caso["descripcion"]))
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
    for ax in ejes[1]:
        ax.set_xlabel("ε en el test (probabilidad de acción al azar)")
    for ax in ejes[:, 0]:
        ax.set_ylabel("Proporción de victorias (%d partidas)" % partidas)
    ejes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Victorias frente a ε en el test (modelos ya entrenados, sin reentrenar)")
    fig.tight_layout()
    ruta = os.path.join("figuras", "exploracion_victorias.png")
    fig.savefig(ruta, dpi=150)
    print("Guardado en", ruta)
