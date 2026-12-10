# StoryAI — Install & Local Setup

Step-by-step setup for running StoryAI locally: what you need, how to
install it, how to configure it, and how to run a short trial before a
full series.

## What you need

| Requirement                    | Why                      | Notes                                                                                                                                                                                                                    |
| ------------------------------ | ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Python 3.11**                | Interpreter + venv       | Recommended runtime for the Qwen3-TTS and PyTorch dependency stack. |
| **ffmpeg** (on `PATH`)         | Per-chapter MP3 encode (loudness normalization) | Used via subprocess only — no `ffmpeg-python` package. Check with `ffmpeg -version`.                                                                                                                                     |
| **A GGUF model**               | The actual writer        | Set `llm_model_path`; this setup uses `C:/AI/Models/gemma-4-12B-it-Q6_K.gguf`. |

PyYAML, rich, Pillow, llama-cpp-python, and Qwen3-TTS are installed by pip.
Painted covers also need `diffusers` and `accelerate` (optional; without
them every book gets a designed cover).

## 1. Create the venv and install

From the repository root:

```powershell
py -3.11 -m venv .venv        # Windows (Linux/macOS: python3.11 -m venv .venv)
.venv\Scripts\activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
# NVIDIA GPU: install CUDA-enabled PyTorch (required for Qwen3-TTS on GPU)
python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
# Optional: painted book covers (cover.style: ai) with Stable Diffusion XL
pip install diffusers accelerate
```

The requirements file selects the llama.cpp CUDA 12.5 wheel for the local
GGUF runtime. Confirm that GPU support is present:

```powershell
python -c "import torch; import llama_cpp; print('CUDA:', torch.cuda.is_available(), '| llama.cpp GPU offload:', llama_cpp.llama_supports_gpu_offload())"
```

It should print `GPU offload: True`.

Check GPU access before running audio synthesis:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

The project selects CUDA automatically for Qwen3-TTS when PyTorch reports
it as available. If CUDA is unavailable, synthesis warns and falls back to
CPU. The CUDA-enabled wheel includes its CUDA runtime; keep your NVIDIA
driver current. See [PyTorch's install selector](https://pytorch.org/get-started/locally/)
for the current supported CUDA wheel options.

`requirements.txt` is the dependency floor (`llama-cpp-python`, `PyYAML`,
`rich`, `qwen-tts`) and selects a CUDA wheel for llama.cpp. For a reproducible
hash-pinned install you can use the
lockfile — **note: `requirements.lock.txt` does not exist yet**; once it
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

Edit `config.yaml` in the project folder:

| Key                 | Meaning                                    | Example                             |
| ------------------- | ------------------------------------------ | ----------------------------------- |
| `premise`           | One-paragraph premise for the series       | `"A lighthouse keeper..."`          |
| `genre`             | Genre label                                | `literary fantasy`                  |
| `tone`              | Narrative tone                             | `atmospheric, melancholic`          |
| `audience`          | Target audience                            | `adult readers of literary fiction` |
| `num_books`         | Books in the series (positive int)         | `3`                                 |
| `book_length`       | Words per book; the planner picks chapter count and lengths | `target_words: 72000` (see README) |
| `chapters_per_book` | Fixed layout only (without `book_length`)  | `24`                                |
| `words_per_chapter` | Fixed layout only (without `book_length`)  | `3000`                              |
| `pov`               | Point of view                              | `third person limited`              |
| `llm_model_path`    | Local GGUF model file                      | `C:/AI/Models/gemma-4-12B-it-Q6_K.gguf` |
| `llm_context_size`  | Model context window                       | `12288`                              |
| `llm_gpu_layers`    | GPU layers (`-1` = all; `0` = CPU)         | `-1`                                 |
| `trial`             | *(optional)* write (and voice) only the first N chapters of book 1, then stop | `chapters: 3`, `audio: true` |
| `voice_sample`      | *(optional)* sample of the narration voice for every scene prompt; written automatically when left out | your own text, or `off` |
| `interiority`       | *(optional)* `light`, `medium` or `heavy` inner thought | `light` |

The other optional sections (`sampling`, `planning`, `review`,
`avoid_patterns`, `tts`) are listed in the README.

**Trial runs:** `config.yaml` ships with `trial: {chapters: 3, audio:
true}`, so a run plans book 1, writes and voices its first three chapters
and stops. For a quicker smoke test of the whole pipeline, run
`run --chapters 1`.

## 3. Check the local model

Smoke-test the configured GGUF (prints the model's reply; no artifacts written):

```powershell
.venv\Scripts\python -m storyai.main --config config.yaml ping
```

Success = the model's reply text is printed.

## 4. Run the pipeline

All commands are run from the repository root (artifacts go to
`output/` relative to the current directory). The CLI is
`python -m storyai.main [global flags] <command>`; the global flag is
`--config PATH` (default `config.yaml`).

| Command | What it does |
|---|---|
| `run [--chapters N] [--no-audio] [--full] [--export {m4b,mp3}]` | Full pipeline: writing + audio. Automatically opens the live localhost progress dashboard. `--chapters N` makes it a trial (book 1's first N chapters), `--no-audio` stops a trial after writing, `--full` ignores the config's `trial` section. `--export` is legacy, no effect (the combined audiobook file was removed; the per-chapter MP3s in `final/<title>/` are the final product). |
| `audio [--chapters N] [--export {m4b,mp3}]` | Audio phase only — **zero LLM calls**. With a `trial` section (or `--chapters N`) it voices the trial chapters of book 1. Automatically opens the live localhost progress dashboard. `--export` is legacy, no effect (see above). |
| `voices` | Render every character in every emotion to `output/series/voices/preview/` for a listen. |
| `status` | Done/pending per pipeline step. |
| `ping` | Trivial LLM round-trip. |
| `write --beats beats.yaml [--book N] [--chapter N]` | Write one chapter from a hand-written beats file (tuning mode). The beats file is a YAML **list of non-empty strings**, one per beat. |

**Recommended first run — a trial:** `config.yaml` ships with `trial:
chapters: 3`, so this plans book 1, writes and voices its first three
chapters, and stops (add `--chapters 1` for a quicker smoke test):

```powershell
.venv\Scripts\python -m storyai.main --config config.yaml run
.venv\Scripts\python -m storyai.metrics output/book_01/chapters --config config.yaml
```

When you are happy, continue with the whole series (the trial chapters
are reused): delete the `trial` section, or run

```powershell
.venv\Scripts\python -m storyai.main --config config.yaml run --full
```

The run and audio commands automatically open the progress dashboard in your
browser and print its localhost URL. It is read-only, updates automatically,
and is available only while the command is running.

On Windows, after completing setup, double-click `run_storyai.bat` in the
repository folder to start or resume the main series with the dashboard. The
batch file uses `.venv\Scripts\python.exe` and `config.yaml`.

```powershell
.venv\Scripts\python -m storyai.main --config config.yaml run
.venv\Scripts\python -m storyai.main --config config.yaml audio
```

### Phase notes

- **Writing phase** loads the configured GGUF model in-process.
- **Audio phase** needs no LLM; StoryAI releases the GGUF before loading
  Qwen3-TTS, so the models do not share GPU memory. It needs `qwen-tts`,
  CUDA-enabled PyTorch for GPU synthesis, and `ffmpeg` on `PATH`.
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
    cover.jpg           # the book cover
  book_02/ ...
final/
  <Author>/             # config `author`, e.g. Ronen Rossin
    <Series>/           # the series name (planner's choice or `series_title`)
      Book 1 - <Title>/ # one folder per book (Audiobookshelf layout)
        01 - <Chapter title>.mp3   # tagged MP3s, cover embedded
        02 - <Chapter title>.mp3
        cover.jpg       # the book cover (also embedded in every MP3)
        desc.txt        # back-cover description (no spoilers)
        reader.txt      # narrator
        metadata.opf    # title, author, narrator, series + number, genre
```

`final/` is ready for Audiobookshelf: copy it into (or add it as) a
library folder. See README.md, *Output layout* and *Covers*, for the
tags and the cover options.

## Troubleshooting

| Symptom                                                                  | Cause / fix                                                                                                                          |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| `llama-cpp-python was installed without GPU offload support` | Install the CUDA-enabled wheel using the command in section 1. |
| `GGUF model file not found` | Check `llm_model_path` in `config.yaml`. |
| `ffmpeg` not found during assembly                                       | Install ffmpeg and make sure it is on `PATH` (`ffmpeg -version`).                                                                    |
| `error: qwen-tts is not installed; install it with: pip install qwen-tts` | Audio phase without Qwen3-TTS. Install it with `pip install qwen-tts`. |
| `error: prior book ledger is corrupt: ...` (or similar "corrupt" errors) | An artifact on disk failed validation. Inspect or delete the named file **and** its `state.json` entry, then re-run.                 |
| `PermissionError [WinError 5]` on a random test during `pytest`          | Known environmental Windows file-locking flake in `atomic_write` (antivirus/`.tmp` lock). Re-run the test once; it passes.           |
| `error: bible.json missing — run the writing phase first`                | You ran `audio` before the writing phase produced the bible. Run `run` (or the writing phase) first.                                 |

## Tests

```powershell
python -m pytest tests/ -q
```
