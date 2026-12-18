"""
Tabla y gráficas HTML de los entrenamientos (como plot_results_html.py de la práctica 7B).
Lee los JSON results/train_*.json que guarda buscador_train.py y dibuja:
  - tabla con la configuración y el resultado del test voraz;
  - recompensa de entrenamiento (media móvil) con los agentes de referencia en la misma gráfica;
  - curva de ε.
"""
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import glob
import json
import os

VENTANA = 100   # media móvil de la recompensa de entrenamiento (como plot_results de buscador_train.py)


def read_results():
    file_paths = sorted(glob.glob(os.path.join('results', 'train_*.json')))
    datos = []
    for file in file_paths:
        with open(file, "r", encoding='utf-8') as f:
            datos.append(json.load(f))
    return datos


def nombre_curva(data):
    """
    Nombre de la leyenda: agente, nivel y semilla.
    """
    config = data['config']
    return config['agente'] + ', nivel ' + str(config['entorno']['nivel']) + ', semilla ' + str(config['semilla'])


def build_results_table(fig, datos):
    time_strings = []
    agentes = []
    niveles = []
    semillas = []
    alphas = []
    gammas = []
    total_episodes = []
    mean_rewards = []
    aleatorios = []
    heuristicos = []
    tiempos = []
    for data in datos:
        config = data['config']
        time_strings.append(data['time_string'])
        agentes.append(config['agente'])
        niveles.append(config['entorno']['nivel'])
        semillas.append(config['semilla'])
        alphas.append(config['params']['alpha'])
        gammas.append(config['params']['gamma'])
        total_episodes.append(config['total_episodes_train'])
        mean_rewards.append('{0:.2f} ± {1:.2f}'.format(data['mean_reward'], data['std_reward']))
        aleatorios.append('{0:.2f} ± {1:.2f}'.format(np.mean(data['rewards_aleatorio']), np.std(data['rewards_aleatorio'])))
        heuristicos.append('{0:.2f} ± {1:.2f}'.format(np.mean(data['rewards_heuristico']), np.std(data['rewards_heuristico'])))
        tiempos.append('{0:.1f}'.format(data['tiempo_train_s']))

    # Tabla en la primera fila
    fig.add_trace(
        go.Table(
            header=dict(
                values=["<b>Fecha</b>",
                        "<b>Agente</b>",
                        "<b>Nivel</b>",
                        "<b>Semilla</b>",
                        "<b>Alfa</b>",
                        "<b>Gamma</b>",
                        "<b>Episodios train</b>",
                        "<b>Test voraz (media ± desv.)</b>",
                        "<b>Aleatorio</b>",
                        "<b>Heurístico</b>",
                        "<b>Tiempo train (s)</b>"],
                fill_color='paleturquoise',
                align='left'
            ),
            cells=dict(
                values=[time_strings, agentes, niveles, semillas, alphas, gammas, total_episodes,
                        mean_rewards, aleatorios, heuristicos, tiempos],
                fill_color='lavender',
                align='left'
            )
        ),
        row=1, col=1
    )


def build_results_graph(fig, datos):
    entornos_dibujados = []
    for data in datos:
        # Recompensa de entrenamiento suavizada (media móvil de VENTANA episodios)
        rewards = np.convolve(np.array(data['rewards_train']), np.ones(VENTANA) / VENTANA, mode='valid')
        fig.add_trace(go.Scatter(
            x=list(range(VENTANA, len(data['rewards_train']) + 1)),
            y=rewards,
            mode='lines',
            name=nombre_curva(data) + ' (media móvil ' + str(VENTANA) + ' ep.)',
            hovertemplate="Episodio %{x}<br>Recompensa: %{y:.2f}"
        ), row=2, col=1)
        # Agentes de referencia: no aprenden, se dibuja la media de su test como línea horizontal.
        # Una sola vez por cada configuración del entorno (son iguales para todos los agentes).
        entorno = json.dumps(data['config']['entorno'], sort_keys=True)
        if entorno not in entornos_dibujados:
            entornos_dibujados.append(entorno)
            n_episodios = len(data['rewards_train'])
            texto_entorno = 'nivel ' + str(data['config']['entorno']['nivel']) + ', semilla ' + str(data['config']['semilla'])
            for nombre, clave, estilo in [('Aleatorio', 'rewards_aleatorio', 'dot'),
                                          ('Heurístico', 'rewards_heuristico', 'dash')]:
                media = float(np.mean(data[clave]))
                fig.add_trace(go.Scatter(
                    x=[1, n_episodios],
                    y=[media, media],
                    mode='lines',
                    line=dict(dash=estilo, color='gray' if clave == 'rewards_aleatorio' else 'black'),
                    name=nombre + ', ' + texto_entorno + ' (media de ' + str(len(data[clave])) + ' partidas)',
                    hovertemplate=nombre + ": %{y:.2f}"
                ), row=2, col=1)
        # Curva de epsilon
        fig.add_trace(go.Scatter(
            x=list(range(1, len(data['epsilons']) + 1)),
            y=data['epsilons'],
            mode='lines',
            name='ε: ' + nombre_curva(data),
            hovertemplate="Episodio %{x}<br>ε: %{y:.3f}"
        ), row=3, col=1)

    n_semillas = len(set(data['config']['semilla'] for data in datos))
    # Tamaño y títulos de los ejes
    fig.update_layout(
        title="Entrenamiento: " + str(len(datos)) + " ejecuciones, " + str(n_semillas) + " semilla(s)",
        width=1600,
        height=1400,
        font=dict(size=14)
    )
    fig.update_xaxes(title_text="Episodio de entrenamiento (nº)", row=2, col=1)
    fig.update_yaxes(title_text="Recompensa total por episodio (puntos)", row=2, col=1)
    fig.update_xaxes(title_text="Episodio de entrenamiento (nº)", row=3, col=1)
    fig.update_yaxes(title_text="ε (probabilidad de acción al azar)", row=3, col=1)


def build_results_html():
    datos = read_results()
    fig = make_subplots(
        rows=3, cols=1,
        vertical_spacing=0.06,
        row_heights=[0.2, 0.5, 0.3],  # tabla, recompensa y epsilon
        specs=[[{"type": "table"}],
               [{"type": "scatter"}],
               [{"type": "scatter"}]],
        subplot_titles=["", "Recompensa de entrenamiento y agentes de referencia", "Epsilon (ε-greedy)"]
    )
    # tabla con los hiperparámetros
    build_results_table(fig, datos)
    # gráficas
    build_results_graph(fig, datos)
    fig.write_html(os.path.join('results', 'buscador_train.html'))
    fig.show()


if __name__ == "__main__":
    build_results_html()
