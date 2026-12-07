# StoryAI — Install & Local Setup

Step-by-step setup for running StoryAI locally: what you need, how to
install it, how to configure it, and how to run a small smoke test before
a full series.

## What you need

| Requirement                    | Why                      | Notes                                                                                                                                                                                                                    |
| ------------------------------ | ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Python 3.11**                | Interpreter + venv       | **Use Python 3.11 specifically** (e.g. `py -3.11`): `kokoro` pins `numpy==1.26.4`, which has no wheel for newer Pythons and its source build needs a C toolchain; 3.11 is the tested runtime. (The dev machine's 3.15.2 venv can run everything *except* the audio phase.) |
| **ffmpeg** (on `PATH`)         | Per-chapter MP3 encode (loudness normalization) | Used via subprocess only — no `ffmpeg-python` package. Check with `ffmpeg -version`.                                                                                                                                     |
| **A local LLM server**         | Writing phase            | Any OpenAI-compatible endpoint; the reference setup is **KoboldCpp** serving `/v1/chat/completions` on port 5001.                                                                                                        |
| **A GGUF model** for KoboldCpp | The actual writer        | Your choice; a mid-size instruct-style model works well for structured JSON output.                                                                                                                                      |

Everything else (PyYAML, rich, openai, kokoro) is installed by pip.

## 1. Create the venv and install

From the repository root:

```powershell
py -3.11 -m venv .venv        # Windows (Linux/macOS: python3.11 -m venv .venv)
.venv\Scripts\activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
# NVIDIA GPU: install CUDA-enabled PyTorch (required for Qwen3-TTS on GPU)
python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
```

Check GPU access before running audio synthesis:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

The project selects CUDA automatically for Qwen3-TTS when PyTorch reports
it as available. If CUDA is unavailable, synthesis warns and falls back to
CPU. The CUDA-enabled wheel includes its CUDA runtime; keep your NVIDIA
driver current. See [PyTorch's install selector](https://pytorch.org/get-started/locally/)
for the current supported CUDA wheel options.

`requirements.txt` is the dependency floor (`openai`, `PyYAML`, `rich`,
`kokoro`). For a reproducible hash-pinned install you can use the
lockfile — **note: `requirements.lock.txt` does not exist yet** (its
generation is blocked on the numpy/kokoro wheel issue above); once it
exists, install with:

```powershell
pip install --require-hashes -r requirements.lock.txt
```

Verify the install:

```powershell
python -m pytest tests/ -q
```

Expect a fully green suite (the one environment-blocked lockfile test
skips itself with a recorded reason until the lockfile exists).

## 2. Configure

Edit `storyai/config.yaml`:

| Key                 | Meaning                                    | Example                             |
| ------------------- | ------------------------------------------ | ----------------------------------- |
| `premise`           | One-paragraph premise for the series       | `"A lighthouse keeper..."`          |
| `genre`             | Genre label                                | `literary fantasy`                  |
| `tone`              | Narrative tone                             | `atmospheric, melancholic`          |
| `audience`          | Target audience                            | `adult readers of literary fiction` |
| `num_books`         | Books in the series (positive int)         | `3`                                 |
| `chapters_per_book` | Chapters per book (positive int)           | `24`                                |
| `words_per_chapter` | Target words per chapter (positive int)    | `3000`                              |
| `pov`               | Point of view                              | `third person limited`              |
| `llm_url`           | Local LLM endpoint, `http(s)://...`        | `http://localhost:5001/v1`          |
| `tts_engine`        | `qwen3tts` (default) or `kokoro`           | `qwen3tts`                          |
| `avoid_phrases`     | *(optional)* style rules the writer avoids | list of strings                     |

`llm_url` is the `/v1` root — the client appends `/chat/completions`
itself.

**Small test config:** `storyai/config.small.yaml` is a ready-made
smoke-run config (1 book × 2 chapters × ~400 words ≈ a dozen LLM calls).
Use it with `--config storyai/config.small.yaml`; leave your real
`config.yaml` untouched.

## 3. Start the LLM server

Example with KoboldCpp (writing phase — keep it **open** during writing):

```powershell
koboldcpp.exe -m path\to\model.gguf --port 5001
```

Smoke-test the endpoint (prints the model's reply; no artifacts written):

```powershell
.venv\Scripts\python -m storyai.main --config storyai/config.yaml ping
```

Success = the model's reply text is printed.

## 4. Run the pipeline

All commands are run from the repository root (artifacts go to
`output/` relative to the current directory). The CLI is
`python -m storyai.main [global flags] <command>`; the global flag is
`--config PATH` (default `storyai/config.yaml`).

| Command | What it does |
|---|---|
| `run [--export {m4b,mp3}]` | Full pipeline: writing + audio. Automatically opens the live localhost progress dashboard. `--export` is legacy, no effect (the combined audiobook file was removed; the per-chapter MP3s in `final/<title>/` are the final product). |
| `audio [--export {m4b,mp3}]` | Audio phase only — **zero LLM calls**; KoboldCpp may be closed. Automatically opens the live localhost progress dashboard. `--export` is legacy, no effect (see above). |
| `status` | Done/pending per pipeline step. |
| `ping` | Trivial LLM round-trip. |
| `write --beats beats.yaml [--book N] [--chapter N]` | Write one chapter from a hand-written beats file (tuning mode). The beats file is a YAML **list of non-empty strings**, one per beat. |

**Recommended first run — the small test:**

```powershell
.venv\Scripts\python -m storyai.main --config storyai/config.small.yaml run
.venv\Scripts\python -m storyai.main --config storyai/config.small.yaml status
```

Then a real series:

```powershell
.venv\Scripts\python -m storyai.main --config storyai/config.yaml run
```

The run and audio commands automatically open the progress dashboard in your
browser and print its localhost URL. It is read-only, updates automatically,
and is available only while the command is running.

On Windows, after completing setup, double-click `run_storyai.bat` in the
repository folder to start or resume the main series with the dashboard. The
batch file uses `.venv\Scripts\python.exe` and `storyai/config.yaml`.

```powershell
.venv\Scripts\python -m storyai.main --config storyai/config.yaml run
.venv\Scripts\python -m storyai.main --config storyai/config.yaml audio
```

### Phase notes

- **Writing phase** needs the LLM server up.
- **Audio phase** needs no LLM (close KoboldCpp so the TTS model never
  shares GPU memory with it), but needs `kokoro` installed and `ffmpeg`
  on `PATH`.
- **Resume is automatic:** every step writes its artifact atomically and
  records completion in `output/state.json`; a rerun re-scans and resumes
  at the first incomplete step. A completed rerun makes zero LLM calls
  and zero synthesis calls.
- A step whose artifact exists but is invalid **fails the run with an
  actionable error naming the file** (delete the artifact and its
  `state.json` entry to redo the step); it is never silently retried.
- **Per-book finalization:** when a book's audio is done, its chapter
  MP3s are moved to `final/<book-title>/` (named after the
  LLM-generated book title), `output/book_XX/` is deleted and the
  book's state cleared — a series-level receipt is written to
  `output/series/finalized_book_XX.json`. Resume still works: a rerun
  after finalization does not redo the book.

## 5. Output layout

```
output/
  state.json            # run-state (which steps are done)
  series/
    bible.json          # series bible (characters, world, rules)
    arc.json            # multi-book arc plan
    voices.json         # voice assignments for TTS
    finalized_book_01.json  # per-book finalization receipt
  book_01/
    outline.json        # per-book outline
    title.json          # LLM-generated book title
    chapters/chapter_01.md
    scripts/chapter_01.script.json   # speaker-tagged TTS script
    audio/              # per-chapter MP3s
  book_02/ ...
final/
  <book-title-slug>/    # one folder per book, named after the LLM-generated title
    chapter_01.mp3
```

`final/<book-title-slug>/` holds the final product: the per-chapter
MP3s, one folder per book. Per-book finalization: when a book's audio
is done, its chapter MP3s are moved to `final/<book-title-slug>/`, its
`output/book_XX/` work tree is deleted and its state reset — only
`output/state.json` and `output/series/` remain (plus the receipt
`output/series/finalized_book_XX.json`). Resume still works: a rerun
after finalization does not redo the book.

## Troubleshooting

| Symptom                                                                  | Cause / fix                                                                                                                          |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| `error: kokoro is not installed; install it with: pip install kokoro`    | Audio phase without the `kokoro` package. Install it — on Python 3.11 (newer Pythons have no numpy wheel; see "What you need"). |
| `error: ... connection refused ...` / ping times out                     | LLM server not running or wrong port. Start KoboldCpp, check `llm_url` (should end in `/v1`).                                        |
| `ModuleNotFoundError: No module named 'openai'`                          | The venv is missing `openai` — `pip install -r requirements.txt` inside it.                                                          |
| `ffmpeg` not found during assembly                                       | Install ffmpeg and make sure it is on `PATH` (`ffmpeg -version`).                                                                    |
| `error: qwen-tts is not installed; install it with: pip install qwen-tts` | Audio phase without the `qwen-tts` package (the default `qwen3tts` engine). Install it with `pip install qwen-tts`, or use `tts_engine: kokoro`. |
| `error: prior book ledger is corrupt: ...` (or similar "corrupt" errors) | An artifact on disk failed validation. Inspect or delete the named file **and** its `state.json` entry, then re-run.                 |
| `PermissionError [WinError 5]` on a random test during `pytest`          | Known environmental Windows file-locking flake in `atomic_write` (antivirus/`.tmp` lock). Re-run the test once; it passes.           |
| `error: bible.json missing — run the writing phase first`                | You ran `audio` before the writing phase produced the bible. Run `run` (or the writing phase) first.                                 |

## Tests

```powershell
python -m pytest tests/ -q
```
