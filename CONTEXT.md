# CONTEXT — TextMining (estado vivo; actualizar al cerrar sesión)

## Corpus
- 82 especiales con transcript en `df_unified.parquet` (84 con IMDb en el informe por comediante); 79 especiales de referencia con audio; 28 con texto y audio.
- Corpus en español (`data/corpus_es/`): la comparación de Alta Comedia se enciende con `ES_MIN` = 8 comediantes; antes la página dice cuántos van.

## Resultados medidos
- Quietud antes del remate (14 nov 2026): Ansioso caminar 0,90 (p = 0,32), gesticular 1,03; La Korte caminar 0,80 (p = 0,09), gesticular 0,91. Ninguno concluyente.

## Limitaciones vigentes
- Scraping de IMDb roto (búsqueda devuelve 202 vacío; cinemagoer da None): imdbID por WebSearch y rating/año a mano en `fetch_new_specials.py`.
