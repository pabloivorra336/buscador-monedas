Tabla 1. Entrenamiento con lava mortal (proporción de episodios por semilla; media ± desviación [mín-máx] entre 10 semillas)

| Método | Muertes en lava ep. 1-20000 | Muertes en lava ep. 1-5000 | Muertes en lava ep. 15001-20000 | Victorias ep. 1-20000 | Victorias ep. 1-5000 | Victorias ep. 15001-20000 |
|---|---|---|---|---|---|---|
| Q-learning | 0,287 ± 0,019 [0,274-0,324] | 0,737 ± 0,036 [0,702-0,798] | 0,132 ± 0,011 [0,116-0,150] | 0,677 ± 0,050 [0,579-0,713] | 0,161 ± 0,111 [0,001-0,260] | 0,863 ± 0,012 [0,841-0,879] |
| SARSA | 0,287 ± 0,013 [0,273-0,308] | 0,742 ± 0,043 [0,693-0,805] | 0,132 ± 0,006 [0,122-0,142] | 0,669 ± 0,034 [0,607-0,701] | 0,125 ± 0,091 [0,004-0,225] | 0,863 ± 0,007 [0,853-0,872] |
| Expected SARSA | 0,291 ± 0,036 [0,256-0,385] | 0,734 ± 0,045 [0,680-0,798] | 0,133 ± 0,012 [0,111-0,155] | 0,656 ± 0,111 [0,354-0,732] | 0,152 ± 0,122 [0,000-0,284] | 0,863 ± 0,013 [0,839-0,886] |

Tabla 2. Test voraz (ε = 0): una partida por modelo (10 semillas por método)

| Método | Meta con umbral | Meta sin umbral | Lava | Tiempo agotado | Pasos: mediana [mín-máx] | Puntos: mediana [mín-máx] | Recompensa: media ± desv. |
|---|---|---|---|---|---|---|---|
| Q-learning | 10/10 | 0/10 | 0/10 | 0/10 | 40 [36-46] | 6 [5-8] | 16,30 ± 0,95 |
| SARSA | 10/10 | 0/10 | 0/10 | 0/10 | 40 [36-44] | 6 [5-6] | 15,80 ± 0,42 |
| Expected SARSA | 10/10 | 0/10 | 0/10 | 0/10 | 40 [36-46] | 6 [5-8] | 16,10 ± 0,74 |

Tabla 3. Comparación entre métodos (regla fijada antes de ver resultados)

| Medida | Método A | Método B | Diferencia de medias (A - B) | Mayor desviación | Conclusión |
|---|---|---|---|---|---|
| muertes ep, 1-5000 | Q-learning | SARSA | -0,005 | 0,043 | no se afirma diferencia |
| muertes ep, 1-5000 | Q-learning | Expected SARSA | 0,003 | 0,045 | no se afirma diferencia |
| muertes ep, 1-5000 | SARSA | Expected SARSA | 0,008 | 0,045 | no se afirma diferencia |
| muertes ep, 15001-20000 | Q-learning | SARSA | 0,001 | 0,011 | no se afirma diferencia |
| muertes ep, 15001-20000 | Q-learning | Expected SARSA | -0,000 | 0,012 | no se afirma diferencia |
| muertes ep, 15001-20000 | SARSA | Expected SARSA | -0,001 | 0,012 | no se afirma diferencia |
| victorias ep, 15001-20000 | Q-learning | SARSA | -0,000 | 0,012 | no se afirma diferencia |
| victorias ep, 15001-20000 | Q-learning | Expected SARSA | -0,000 | 0,013 | no se afirma diferencia |
| victorias ep, 15001-20000 | SARSA | Expected SARSA | 0,000 | 0,013 | no se afirma diferencia |

Notas:
- Nivel 2 con lava mortal (pisar lava: -10 y acaba), umbral de 5 puntos, límite de 50 pasos, penalización por paso 0, 20000 episodios de entrenamiento, semillas 10-19 (10 semillas por método).
- Hiperparámetros: los de final.yaml (Q-learning α = 0.05, γ = 0.97; SARSA α = 0.02, γ = 0.99; Expected SARSA α = 0.02, γ = 0.9).
- Tabla 1: para cada semilla se calcula la proporción de episodios del tramo que acaban en lava (lava_train) o en victoria (victorias_train); después, media ± desviación (ddof = 1) y mínimo-máximo entre las 10 semillas.
- Las muertes del entrenamiento se miden con exploración (epsilon), así que describen el comportamiento mientras aprende, no el de la política final.
- Tabla 2: una partida voraz por modelo con el entorno de su JSON; el test es determinista y su recompensa coincide con la media de rewards_test del JSON. Las cuatro primeras columnas cuentan cuántas semillas acaban de cada forma. Victoria: meta con puntos ≥ umbral.
- Tabla 3: para cada par de métodos se compara la diferencia de medias con la mayor de las dos desviaciones entre semillas (ddof = 1). Si |diferencia| < esa desviación, no se afirma diferencia.
