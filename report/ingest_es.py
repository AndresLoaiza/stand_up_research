"""Add a Spanish stand-up show from YouTube to the Spanish reference corpus (data/corpus_es/<video id>/).

Spanish shows are compared only with Spanish shows transcribed the same way: English transcripts are
written by people and timed by IMDb runtime, Spanish ones come from Whisper, so mixing them made every
Alta Comedia member "slower" and "more about himself" than the English corpus.

Same pipeline as Alta Comedia's own shows (Analisis_videos): Whisper large-v3 with word timestamps, then
TIC-TALK (room memory, chained dry stretches, stillness before the punchline). The video is deleted at
the end (only the measurements are kept).

Usage (any python; the heavy steps run in the Analisis_videos venv):
  python report/ingest_es.py URL --comediante "Nombre Apellido" [--varios]
  --varios: more than one person on stage (stillness before the punchline is then not measured)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AV = ROOT.parent / "Analisis_videos"
PY = AV / ".venv" / "Scripts" / "python.exe"
YTDLP = AV / ".venv" / "Scripts" / "yt-dlp.exe"
CORPUS = ROOT / "data" / "corpus_es"
YT = ["--js-runtimes", "node", "--no-playlist"]  # without a JS runtime YouTube answers 403


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--comediante", required=True)
    ap.add_argument("--varios", action="store_true")
    a = ap.parse_args()

    info = json.loads(subprocess.run([str(YTDLP), *YT, "-J", a.url], capture_output=True, check=True,
                                     encoding="utf-8").stdout)
    out = CORPUS / info["id"]
    out.mkdir(parents=True, exist_ok=True)
    meta = {"comediante": a.comediante, "titulo": info["title"], "canal": info.get("channel"),
            "url": info["webpage_url"], "duracion_s": info.get("duration"), "subido": info.get("upload_date"),
            "idioma_youtube": info.get("language"), "solo_en_tarima": not a.varios}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    video = AV / "Videos_raw" / "corpus_es" / f"{info['id']}.mp4"
    if not video.exists():
        video.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(YTDLP), *YT, "-f", "18/b[height<=480]", "-o", str(video), a.url], check=True)
    env = {**os.environ, "AC_SHOW": "corpus_es", "AC_FECHA": info["id"], "AC_VIDEO": str(video),
           "AC_OUT": str(out), "PYTHONIOENCODING": "utf-8"}
    if not (out / "transcript.json").exists():
        subprocess.run([str(PY), "scripts/01_transcribe.py"], cwd=AV, env=env, check=True)
    subprocess.run([str(PY), "scripts/tictalk.py", *(["--sin-pose"] if a.varios else [])], cwd=AV, env=env, check=True)
    video.unlink()
    (out / "audio_mono16k.wav").unlink(missing_ok=True)  # tictalk's YAMNet input (~110 MB/h); frames_yamnet.npz keeps the result
    print(f"listo: {out}")


if __name__ == "__main__":
    main()
