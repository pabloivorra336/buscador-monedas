| Método | Hiperparámetros | Test voraz (media ± desv.) | Test mín / máx | Partidas ganadas en test (%) | Éxito train (últimos 100 ep.) | Éxito train (ep. 15001-20000) | Ep. hasta umbral: mediana [mín-máx] (alcanzan) | Tiempo medio train (s) |
|---|---|---|---|---|---|---|---|---|
| Aleatorio | - | -9,31 ± 1,68 | -15 / -6 | 0,0 % (0/1000) | - | - | - | - |
| Heurístico | - | -15,00 ± 0,00 | -15 / -15 | 0,0 % (0/1000) | - | - | - | - |
| Q-learning | α = 0,05, γ = 0,97 | 16,50 ± 0,85 | 16 / 18 | 100,0 % (1000/1000) | 0,991 | 0,918 | 4377 [2726-11684] (10/10) | 20,6 |
| SARSA | α = 0,02, γ = 0,99 | 16,60 ± 0,97 | 16 / 18 | 100,0 % (1000/1000) | 0,990 | 0,989 | 3306 [2497-6679] (10/10) | 12,1 |
| Expected SARSA | α = 0,02, γ = 0,90 | 14,80 ± 6,03 | -2 / 19 | 90,0 % (900/1000) | 0,834 | 0,832 | 3167 [2336-6594] (9/10) | 21,0 |

Notas:
- Nivel 2 (umbral de 5 puntos, límite de 50 pasos, penalización por paso 0), 20000 episodios de entrenamiento, semillas 10-19 (10 semillas).
- Q-learning, SARSA y Expected SARSA: test voraz (ε = 0) de 100 partidas por semilla; media ± desviación (ddof = 1) de la media de cada semilla.
- Aleatorio y heurístico: 1000 partidas (100 por semilla); media ± desviación (ddof = 1) de todas las partidas.
- Partidas ganadas en test: partidas con recompensa ≥ 15 sobre el total de partidas (10 semillas x 100 partidas = 1000 en todas las filas). En los agentes el test voraz es determinista, así que las 100 partidas de una semilla dan el mismo resultado.
- Umbral de rendimiento: tasa de victorias ≥ 80 % en una ventana móvil de 100 episodios.
- Hardware: Intel(R) Core(TM) Ultra 7 258V, 8 núcleos lógicos, 31,4 GB de RAM, Windows-10-10.0.26300-SP0, Python 3.11.18 (solo CPU).
