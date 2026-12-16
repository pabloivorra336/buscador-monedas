| Penalización por paso | Método | Victorias | Pasos: mediana [mín-máx] | Puntos: mediana [mín-máx] | Meta con umbral | Meta sin umbral | Tiempo agotado |
|---|---|---|---|---|---|---|---|
| 0 | Q-learning | 10/10 | 43 [40-48] | 6 [6-8] | 10 | 0 | 0 |
| 0 | SARSA | 10/10 | 40 [40-46] | 6 [6-8] | 10 | 0 | 0 |
| 0 | Expected SARSA | 9/10 | 40 [40-50] | 6 [6-9] | 9 | 0 | 1 |
| -0,05 | Q-learning | 9/10 | 39 [36-50] | 5 [0-8] | 9 | 0 | 1 |
| -0,05 | SARSA | 10/10 | 40 [36-48] | 6 [5-8] | 10 | 0 | 0 |
| -0,05 | Expected SARSA | 9/10 | 40 [40-50] | 6 [6-9] | 9 | 0 | 1 |
| -0,1 | Q-learning | 10/10 | 40 [36-48] | 6 [5-8] | 10 | 0 | 0 |
| -0,1 | SARSA | 10/10 | 44 [36-48] | 7 [5-8] | 10 | 0 | 0 |
| -0,1 | Expected SARSA | 10/10 | 43 [36-50] | 7 [5-9] | 10 | 0 | 0 |
| -0,25 | Q-learning | 10/10 | 36 [36-42] | 5 [5-7] | 10 | 0 | 0 |
| -0,25 | SARSA | 10/10 | 36 [36-42] | 5 [5-7] | 10 | 0 | 0 |
| -0,25 | Expected SARSA | 10/10 | 40 [36-46] | 6 [5-8] | 10 | 0 | 0 |
| -0,5 | Q-learning | 10/10 | 36 [36-36] | 5 [5-5] | 10 | 0 | 0 |
| -0,5 | SARSA | 4/10 | 50 [36-50] | 4,5 [-2-8] | 4 | 0 | 6 |
| -0,5 | Expected SARSA | 10/10 | 36 [36-40] | 5 [5-6] | 10 | 0 | 0 |

Notas:
- Nivel 2 (umbral de 5 puntos, límite de 50 pasos), semillas 10-19 (10 semillas por fila).
- Una partida voraz (ε = 0) por semilla con el modelo entrenado y el entorno de su JSON; el test es determinista y su recompensa coincide con la media de rewards_test del JSON.
- Victoria: llegar a la meta con puntos ≥ umbral. Las tres últimas columnas cuentan cuántas semillas acaban de cada forma.
- Mediana, mínimo y máximo entre las 10 semillas.
