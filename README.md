# Predictor del Mundial 2026

Modelo estadístico que estima los goles de cada partido del Mundial 2026, simula el torneo completo y lo muestra en una aplicación web hecha con Streamlit.

*Statistical model (Poisson/Dixon-Coles) that forecasts 2026 World Cup matches, simulates the whole tournament and shows it in a Streamlit web app.*

![Análisis de un partido en la aplicación](docs/img/partido-individual.png)

## Resultados

El modelo se entrenó con 12,678 partidos internacionales (de 2010 a julio de 2023) y se evaluó con los 3,170 partidos siguientes, que no vio al entrenar.

| Medida | Modelo | Referencia simple |
|---|---:|---:|
| Aciertos en gana, empata o pierde | 60.9 % | 47.5 % (apostar siempre al local) |
| Log-loss (menor es mejor) | 0.859 | 1.053 (usar siempre las frecuencias promedio) |

Con los resultados reales hasta el 20 de junio de 2026 y 1,000 simulaciones del resto del torneo, los favoritos eran España (16.4 %), Argentina (15.4 %) y Francia (11.8 %). Esa corrida usó un cuadro de eliminatorias provisional.

Las cifras salen de [`phase03_metrics.json`](reports/phase03_metrics.json), [`phase03_validation_predictions.csv`](data/predictions/phase03_validation_predictions.csv) y [`phase05_champion_probabilities.csv`](data/predictions/phase05_champion_probabilities.csv).

## Qué hace

- **Partido individual:** goles esperados, probabilidad de cada resultado, marcadores más probables, más o menos goles y si ambos anotan.
- **Torneo completo:** tablas de grupo, mejores terceros, cruces de dieciseisavos y eliminatorias hasta la final.
- **Escenarios:** permite escribir marcadores a mano, incluso de partidos ya jugados, y recalcular el torneo.
- **Modelo contra realidad:** compara los pronósticos con los resultados.

## Cómo funciona

1. Limpia el historial de partidos internacionales.
2. Calcula 144 variables previas a cada partido, como Elo, racha y goles recientes.
3. Ajusta dos regresiones de Poisson, una por equipo, con la corrección de Dixon-Coles para marcadores bajos.
4. Simula los partidos pendientes con esos goles esperados.

## Estado

Los datos llegan hasta la fase de grupos: la última actualización fue el 28 de junio de 2026. La actualización automática se detuvo ahí y ahora solo se puede lanzar a mano.

## Ejecutar la app

Instalar dependencias:

    pip install -r requirements.txt

Ejecutar Streamlit:

    streamlit run app.py

## Actualizar datos y torneo

    python scripts/update_worldcup_state.py --scope full

## Simular escenario manual

Crear plantilla:

    python scripts/simulate_scenario.py --create-template data/scenarios/manual_results.csv

Ejecutar escenario:

    python scripts/simulate_scenario.py --input data/scenarios/manual_results.csv --scenario-name prueba --seed 42

Ejecutar escenario permitiendo modificar partidos ya jugados:

    python scripts/simulate_scenario.py --input data/scenarios/manual_results.csv --scenario-name contrafactual --seed 42 --allow-overwrite-played

## Notebooks

- notebooks/Mundial_2026_Predictor_Colab.ipynb
- notebooks/Mundial_2026_Scenario_Simulator_Colab.ipynb

## Documentación

- docs/STREAMLIT_APP.md
- docs/SCENARIO_SIMULATOR.md
- docs/COLAB_USAGE.md
- docs/DEPLOYMENT.md

## Despliegue online

La app está preparada para publicarse con GitHub y Streamlit Community Cloud.

Archivo principal:

    app.py

## Limitaciones

Este proyecto es una herramienta estadística y de simulación. No garantiza resultados deportivos reales.

Actualmente no integra oficialmente córners, tarjetas, tiros, posesión ni datos tácticos avanzados.

## Nota visual y legal

La app usa una identidad visual propia inspirada en el ambiente del Mundial 2026. No usa logos oficiales de FIFA ni pretende representar una app oficial.

## Autor

Omar García · [github.com/omargah](https://github.com/omargah)
