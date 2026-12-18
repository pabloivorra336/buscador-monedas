# Figura del experimento con lava mortal (nivel 2, semillas 10-19)
# Solo usa los 30 JSON de results/lava/ (con las comprobaciones de analisis_lava.py)
import os

import matplotlib.pyplot as plt
import numpy as np

from scripts.figuras_scripts.analisis_lava import cargar_resultados_lava
from scripts.figuras_scripts.analisis_final import METODOS, NOMBRES, DDOF
from scripts.figuras_scripts.plot_final import media_movil, COLORES, ESTILOS, VENTANA

TAMANO_LETRA = 15


def curvas_lava(clave):
    # Media móvil por semilla y luego media y desviación (ddof = 1) entre semillas
    salida = {}
    for metodo in METODOS:
        por_semilla = np.array([media_movil(np.array(d[clave], dtype=float), VENTANA)
                                for _, d in cargar_resultados_lava(metodo)])
        salida[metodo] = (np.mean(por_semilla, axis=0), np.std(por_semilla, axis=0, ddof=DDOF))
    return salida


def figura_lava_muertes():
    plt.rcParams.update({"font.size": TAMANO_LETRA})
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.5), sharex=True)
    paneles = [("lava_train", "Muertes en lava", "Proporción de episodios que acaban en lava"),
               ("victorias_train", "Victorias", "Proporción de victorias (meta con ≥ 5 puntos)")]
    for ax, (clave, titulo, etiqueta_y) in zip(axs, paneles):
        medias = curvas_lava(clave)
        for metodo in METODOS:
            media, desv = medias[metodo]
            x = np.arange(VENTANA, VENTANA + len(media))
            ax.plot(x, media, ESTILOS[metodo], color=COLORES[metodo], linewidth=2, label=NOMBRES[metodo])
            ax.fill_between(x, media - desv, media + desv, color=COLORES[metodo], alpha=0.12)
        ax.set_title(titulo)
        ax.set_xlabel("Episodios de entrenamiento")
        ax.set_ylabel(etiqueta_y + "\n(media móvil de %d episodios)" % VENTANA)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axs[1].legend(title="10 semillas (10-19)", loc="lower right")
    fig.suptitle("Entrenamiento con lava mortal, nivel 2 (media ± desviación (ddof = %d) de 10 semillas)" % DDOF)
    fig.tight_layout()
    ruta = os.path.join("figuras", "lava_muertes.png")
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print("Guardada:", ruta)


if __name__ == "__main__":
    figura_lava_muertes()
