# LyricsSearch - Vietnamese Song Recognition

Find a Vietnamese song from a short audio clip or from a few lines of its lyrics, even when the transcription or the typed text is partly wrong.

Live demo: https://lyricssearch.vercel.app

### Demo availability

The web app on Vercel needs the backend server to be running. The server is **not online 24/7**: the product owner starts and stops it on demand. This is a personal project that is not yet aimed at wide deployment, and it has no dedicated hosting infrastructure. Searches on the demo only work while the server is on. To try the system at any time, run it locally (see [Run locally](#run-locally)).

## Features

- Search by recording from the microphone, uploading a WAV/MP3 file, or typing lyrics.
- Hybrid ranking that combines lyrics retrieval with audio similarity.
- Audio signal analysis (spectrogram, MFCC, chromagram and other features).
- Accounts with role-based access control: administrators can collect new songs, view WER/CER reports and manage users.

## How it works

```
audio -> faster-whisper (ASR) -> lyrics retriever (SBERT + FAISS, character n-grams, fuzzy match) --+
  |                                                                                                +-> ranked songs
  +----> CLAP audio encoder -> Qdrant vector search -----------------------------------------------+
```

| Component | Technology |
|---|---|
| Speech recognition | faster-whisper `small`, int8, CPU, beam size 3, Vietnamese/English detection |
| Lyrics retrieval | `paraphrase-multilingual-MiniLM-L12-v2` + FAISS, TF-IDF character n-grams, RapidFuzz |
| Audio embedding | LAION-CLAP HTSAT-tiny (512 dimensions) |
| Databases | MongoDB (metadata and lyrics), Qdrant (audio vectors), SQLite (accounts) |
| Web | Starlette + Uvicorn API, single-page front end, Docker Compose, ngrok, Vercel |

The models are pre-trained. The project does not train or fine-tune its own model.

## Results

### Dataset

| Item | Count |
|---|---|
| Songs in the catalogue | 1,873 |
| Songs labelled as Vietnamese | 1,404 |
| Songs in the full lyrics index | 1,094 (178,741 vectors) |
| Audio snippets (about 30 s each) | 1,423 |

These are the figures for the author's full data set. The repository itself contains only part of it (see [Data](#data)).

### Lyrics search from audio

100 query clips of about 12.7 s, cut from the original recordings. CPU only (Intel Core i5-8265U).

| Configuration | Top-1 | Top-3 |
|---|---|---|
| SBERT + FAISS only (baseline) | 21% | 24% |
| Hybrid lyrics retriever | 89% | 90% |
| Hybrid lyrics retriever, correct lyrics as input (no ASR errors) | 97% | 98% |

- Transcription time: 5.4 s on average, 6.1 s at the 90th percentile.
- ASR word error rate on these clips: 47%. The retriever is designed to tolerate these errors.

### Audio-only matching (CLAP)

150 queries against 300 songs.

| Query | Top-1 | Top-3 |
|---|---|---|
| Clean clip taken from the indexed segment | 80% | 93% |
| Clean clip taken from a different segment of the song | 29% | 49% |

### Limitations

- The queries are cuts of the original recordings. Accuracy for people singing or humming has not been measured.
- Audio-only matching is weak outside the indexed segment and under noise, pitch or tempo changes.

## Run locally

Requirements: Git, Docker Desktop, and an internet connection for the first run (libraries and models are downloaded).

### 1. Clone

```bash
git clone https://github.com/DucDuong261/LyricsSearch.git
cd LyricsSearch
```

### Data

| Data | In the repository | Full set |
|---|---|---|
| Song metadata and lyrics (`dataset/dataset_processed.json`) | 1,873 songs | 1,873 songs |
| Lyrics index (`lyrics_db.index`, `id_mapping.json`) | 111 songs | 1,094 songs |
| Audio snippets (`dataset/snippets/`) | 397 files | 1,423 files |

The full index is larger than GitHub's file size limit. Download `LyricsSearch-data-index.zip` (about 250 MB) from [Google Drive](https://drive.google.com/drive/folders/1e0no-Wxh3dRtNQvVE5JUQjVHHi8qrLV4?usp=sharing) and extract it into the project folder, overwriting `lyrics_db.index` and `id_mapping.json`. Do this before building the containers.

The archive contains the lyrics index only. Audio matching uses the 397 snippets included in the repository. Without the archive the system still runs, but lyrics search covers only 111 songs.

### 2. Start

```bash
docker compose up -d --build
docker compose --profile seed run --rm seed   # first run only: load MongoDB and build the audio index
```

Open http://localhost:8000. The first start takes a while. `http://localhost:8000/api/status` reports `"ready": true` when the models are loaded.

To stop:

```bash
docker compose down
```

### Administrator account (optional)

Searching needs no account. To use the administration pages, copy `.env.example` to `.env`, set `ADMIN_USERNAME` and `ADMIN_PASSWORD`, then run `docker compose up -d` again.

### Public access (optional)

Set `NGROK_AUTHTOKEN` and `NGROK_DOMAIN` in `.env`, then:

```bash
docker compose --profile tunnel up -d
python deploy/build_site.py --out site --backend-url https://<your-domain>.ngrok-free.dev --proxy-header ngrok-skip-browser-warning=1
```

Vercel serves the `site/` folder from the `main` branch.

## Development

Run without Docker (MongoDB on port 27017 and Qdrant on port 6333 must be running):

```bash
pip install -r requirements.txt
python -m uvicorn webapp.server:app --port 8000
```

Rebuild the indexes after the catalogue changes:

```bash
python -m scripts.build_index_from_mongo   # lyrics -> FAISS
python pipeline/build_audio_index.py       # audio -> CLAP -> Qdrant
```

Collect new songs:

```bash
python pipeline/data_agent.py --limit 10
```

Run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Project layout

```
lyricssearch/      Core package: configuration, ASR, retrieval, audio encoder, fusion, evaluation
webapp/            API server, authentication and front end
site/              Static front end served by Vercel
pipeline/          Data collection and indexing
scripts/           Benchmarks, index building, CLI demo, start scripts
streamlit_app/     Earlier Streamlit interface
experiments/       Audio robustness and timing experiments
deploy/            Static site builder
tests/             Automated tests
dataset/           Song metadata, sample audio and benchmark results
docs/              Design diagrams, test evidence, song list
skill/             Stand-alone lyrics search skill
lyrics_db.index    FAISS lyrics index (sample)
id_mapping.json    Mapping from index rows to songs (sample)
```

Command line tools are run from the project root, for example `python -m scripts.demo`.
