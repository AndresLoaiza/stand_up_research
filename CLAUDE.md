# CLAUDE.md

Text mining on stand-up comedy transcripts cross-referenced with IMDb
metadata. The headline question the project is built around:
*¿qué del lenguaje, sentimiento y temas correlaciona con el rating IMDb
de un especial?*

Repo: [AndresLoaiza/stand_up_research](https://github.com/AndresLoaiza/stand_up_research).

## Dataflow (read this before touching parquets)

`df_unified.parquet` (en `data/data_frame/`) es el dataset de análisis; los derivados los escribe `analysis/precompute.py`.

**Rule**: after editing any source parquet or cleaning/lexicon code, run
`python analysis/precompute.py` to regenerate the derived parquets.
`load_unified()` automatically prefers the enriched parquet when it
exists, which keeps dashboard tabs under 1s instead of 25s.

UI principal: `python -m streamlit run dashboard/app.py`.

## Audio: la risa medida en el video _(nov 2026)_

`audio/` mide la reacción del público escuchando los videos de `D:\ANDRES\Stand up` (79 especiales
de referencia, sin duplicados) y los shows propios de Alta Comedia que ya tienen audio en
`Analisis_videos/output/`. Se cruza con el texto por `imdbID` (28 especiales tienen las dos fuentes).

`audio/extraer_risas.py` y `audio/quietud.py --pose` corren con el venv de Analisis_videos (YAMNet/pose necesitan mediapipe; ~1 h todo). El resto con python normal.

**La web de Alta Comedia lee de aquí** _(regla de Andrés, 8 dic 2026: se actualiza cada vez que
entra información)_. `/admin/reportes` usa, vía `Analisis_videos` (32 → 33), los cuadros de
`data/audio/frames/alta-comedia-*.npz`, la medida de risa de `audio/metricas.py` y los cortes por
comediante de `audio/segmentos.py` (`HNUC`, `tramos_alto_riesgo()`). `extraer_risas.py` sube solo
si sacó cuadros nuevos de un show propio; `33_subir_analisis.py --todos` (lo corre `Base_Datos`
en cada build) recalcula las funciones cuyos cuadros o `metricas.py` son más nuevos que su
análisis. Si se cambian a mano los cortes de `segmentos.py`, correr
`Analisis_videos/scripts/33_subir_analisis.py --todos`.

Dashboard: pestaña "🔊 Risa medida (audio)" (`dashboard/audio_tab.py`). Responde al filtro de
comediantes y años de la barra lateral (no al de rating ni votos: casi ningún especial con audio los
tiene). La lista de comediantes incluye a los que solo tienen audio y a los integrantes de Alta
Comedia; si el filtro deja sin transcripciones, el dashboard muestra solo la parte de audio.

**Por comediante** (`audio/segmentos.py` -> `df_audio_comediantes.parquet`): solo en *Hoy Nace un
Chiste* (4 sets, cortes verificados con fotogramas) y *Comedia de Alto Riesgo* (turnos de
`Analisis_videos/.../juegos.json`). Dentro de un show todos comparten grabación, así que el nivel
sí se compara; el índice del show (1 = promedio de esa noche) es la medida justa. NAPE y Fuera de
Charla no tienen turnos: la identificación por voz de `Analisis_videos/23_speakers.py` no funcionó.
También entran los shows completos de una sola persona (Ansioso y el set de La Korte), para ver a cada
integrante en todos sus formatos; ahí el índice no aplica. La sección "La curva de un show" compara
cualquier show (por defecto Ansioso) contra la franja central de los especiales y lista los décimos flojos.

**Quietud antes del remate** (`audio/quietud.py` -> `df_audio_quietud.parquet`, idea de TIC-TALK): solo
en shows con una persona en tarima (Ansioso y el set de La Korte). Mide por separado **caminar**
(centro de caderas) y **gesticular** (muñecas), en largos de torso por segundo, en los 3 s antes de las
reacciones fuertes (tercio superior por masa) contra momentos al azar a más de 6 s de una reacción.
Separados a propósito: el movimiento total daba 1,10 (más movimiento) y caminar solo 0,90. Mismo
criterio que `Analisis_videos/scripts/tictalk.py`, que lo calcula en cada show nuevo con
`"solo_en_tarima": true`; si se cambia uno, cambiar el otro. Es correlación, y la reacción llega medio segundo o un segundo después del remate.

**Registro de shows propios** (`data/audio/propios.json`, dic 2026): `catalogo.py`, `segmentos.py`
(shows solos), `quietud.py` (los que traen `pose`) y `report/build_data.py` (integrantes) leen de aquí.
Lo llena `Analisis_videos/scripts/36_registrar_textmining.py` al final de cada análisis (regla de Andrés,
4 dic 2026: todo video analizado queda registrado aquí) y recalcula catálogo, métricas, sala, segmentos y
quietud. Los shows de stand-up de una persona llegan recortados al set del protagonista, sin presentador
ni abridores (`Analisis_videos/scripts/37_recortar_set.py`). Lo ya registrado no se pisa: se edita a mano.

Lo que hay que saber antes de concluir algo:
- **Se mide "reacción" (risa + aplauso), umbral 0,05.** En mezclas de TV la voz del comediante
  domina y YAMNet le da a la risa probabilidades bajas o la llama "aplauso". El umbral de
  `Analisis_videos/02b` (0,25, solo risa) encontró el 5 % de las risas marcadas en subtítulos
  para sordos; este, el 76 % (mediana de los especiales con subtítulos con hora).
- **El nivel (reacciones por minuto) depende de la grabación.** `hallazgos.py` mide qué parte de
  la varianza de cada métrica ocurre dentro de un mismo comediante: si es casi toda, la métrica
  dice más de la mezcla de sonido que del comediante. Preferir las métricas relativas a cada
  show (forma por décimos, concentración, posición de los picos).
- Se guardan los cuadros (`data/audio/frames/*.npz`, ~50 KB cada uno, en el repo) para poder
  recalcular con otro umbral sin volver a escuchar todo.
- Los shows propios son grabaciones de celular o cámara en sala, en español y en formatos
  distintos (panel, juegos, dúo): comparables entre sí, no de igual a igual con un especial de TV.

## Informe por comediante _(nov 2026)_

`report/` genera un PDF de una página por comediante (38 del corpus + 4 de Alta Comedia + anexo de los
que solo tienen audio + validación). Corpus ampliado: además de los 84 con IMDb, toma de
`raw_transcripts.parquet` todo especial cuyo título nombra al comediante (`build_comedian_corpus` en
`analysis/core.py`; el registro de cada decisión queda en `report/emparejamiento.csv`).

```bash
python report/fetch_wiki.py      # bios Wikidata/Wikipedia + fotos Commons con licencia -> report/wiki_cache.json, report/img/
python report/build_data.py      # todos los números -> report/report_data.json (N_BOOT=20 para depurar rápido)
python report/validate.py        # atribución, temas vs Wikipedia, marcas de risa vs YAMNet -> agrega "validacion" al JSON
python report/render.py          # plantilla Jinja2 -> informe.html -> informe_comediantes.pdf (Chrome headless)
python report/check_numbers.py   # falla si el PDF muestra un número que no está en report_data.json
```

- La plantilla no lleva dígitos fijos: todo número sale del JSON ya formateado; si agregas texto con
  números, ponlo en `meta` o el chequeo falla.
- `validate.py` reescribe el JSON: córrelo después de `build_data.py`, nunca al revés.
- El PDF es para comediantes, no para estadísticos: la plantilla imprime palabras («muy rápida»,
  «normal»), no percentiles ni p. Los números técnicos siguen en el JSON (deciden el nivel en
  `nivel()`: si el intervalo toca la mediana, dice «normal»). Las marcas `[laughter]` no coinciden
  con el audio (validación 3), así que «palabras entre risas» ya no se calcula.
- **Alta Comedia solo se compara con shows en español** _(30 nov 2026)_. Contra el corpus en inglés
  los cuatro salían «muy despacio» y «casi todo de sí»: error de medida. Los minutos contaban risas y
  huecos que Whisper no transcribió (en Hoy Nace un Chiste, hasta la mitad del set), y el inglés viene
  de transcripción humana dividida por el runtime de IMDb. Ahora la velocidad en español es palabras
  por minuto *hablado* (pausas de más de `PAUSA_MAX_S` = 2 s no cuentan), y la comparación (estilo,
  temas, lecciones) se enciende cuando `data/corpus_es/` tiene `ES_MIN` = 8 comediantes; antes la
  página dice cuántos van. Agregar un show:
  `python report/ingest_es.py URL --comediante "Nombre" [--varios]` (yt-dlp con `--js-runtimes node`
  o YouTube da 403; Whisper large-v3 y `tictalk.py` de Analisis_videos con `AC_OUT`; borra el video).
  Transcripciones y `.npz` quedan locales (gitignore); `meta.json` y `tictalk.json` sí se versionan.
- Avast re-firma HTTPS: los scripts que bajan de Wikimedia usan `truststore` (almacén de Windows).
- Wikimedia limita (429): `fetch_wiki.py` es incremental y reintenta solo lo incompleto; miniaturas de
  330 px (tamaño estándar; otros anchos los bloquea).

## Conventions and gotchas

Limpieza en `clean_for_analysis` y dedup de comediantes en `load_unified()` (`COMEDIAN_OVERRIDES`): ver docstrings antes de tocar.

**Dataset philosophy**: the dataset only contains shows we *actually
have transcripts for*. If a backfill run can't find a
transcript, the row is dropped from `df_unified.parquet` and
`df_imdb.parquet`. This is intentional — partial rows pollute every
analysis.

**Curated topics, not LDA**: an early version had a dynamic LDA tab.
On this corpus (~80 small, profanity-heavy docs) LDA produced messy
topics dominated by curse words and foreign-language bits. Replaced
with 8 hand-curated themes scored by stem-prefix lexical matching
(`analysis/compute_curated_topics.py`). To add or rebalance themes,
edit `THEMES` in that file and re-run `precompute.py`. **Do not
re-introduce dynamic LDA without strong reason.**

**Catchphrases and Clustering UI removed**: the user found them not
useful for their workflow. The underlying functions
(`catchphrases_by_comedian`, `cluster_comedians`) still exist in
`analysis/core.py` and the notebook for any future revival, but
**do not add them back to the dashboard without asking**.

**IMDb scraping is broken**: `imdb.com/search/title/?...` returns
HTTP 202 with an empty body for bot detection, and `cinemagoer`
returns `None` because IMDb changed their HTML. For new shows we
get the imdbID via WebSearch and provide rating/year manually in
`fetch_new_specials.py`. Do not waste time trying to scrape IMDb
search live.

## Code style

- This is a personal research project; prefer terse, readable code
  over heavy abstraction.
- New analysis functions should live in `analysis/core.py` and be
  exposed in `analysis/__init__.py` so both notebook and dashboard
  can import them.
- Streamlit caches: use `@st.cache_data` for dataframe-returning
  helpers and `@st.cache_resource` for static lookup tables.
- Spanish is the project's working language for UI strings,
  commit messages and explanations. Python code (identifiers,
  comments inside functions) is English.

## Things the user has said NOT to do

- The `comedian` field from scraping is unreliable (`"Stand-up
  transcripts"` etc.); the fallback parser in `load_unified` is the
  source of truth.

Estado vivo: `CONTEXT.md`.
