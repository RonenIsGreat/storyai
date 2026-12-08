# StoryAI

Two-phase local LLM series writer + audiobook pipeline, built around a
persistent state model: every step writes its artifact **atomically**
(write temp file, then `os.replace`) and records completion in a
run-state file, so **resume = re-scan of completed artifacts**.

## The two phases

1. **Writing phase** — StoryAI loads the configured GGUF model in-process
   with llama.cpp and offloads its layers to the GPU.
   Flow: premise → series bible (`bible.json`) → arc plan (`arc.json`)
   → per-book outline (`outline.json`) → book title (LLM-generated,
   `book_XX/title.json`; used for the spoken announcement at book
   start and the final folder name) → speaker-tagged, emotion-tagged scene blocks
   (`chapters/chapter_NN.blocks.json`) → chapter Markdown and a TTS script
   (`scripts/chapter_NN.script.json`) rendered from the same blocks.
   Dialogue speakers are assigned while each scene is written; no later
   speaker-inference pass is used.
2. **Audio phase** — StoryAI releases the GGUF before loading Qwen3-TTS,
   so the models do not share GPU memory. Flow: TTS script → per-line audio →
   per-chapter loudness-normalized MP3 via `ffmpeg` (subprocess; no
   ffmpeg-python). The narrator speaks a short announcement at book
   start (the LLM-generated book title, and "Book N." for books after
   the first) and at each chapter start (the chapter number, e.g.
   "Chapter one."); these are prepended in memory to the TTS script
   before synthesis — the on-disk script file is unchanged.

Audio synthesis uses **Qwen3-TTS** with one stable, persona-specific
reference clip per character. Every line from a character is cloned from that
same reference, avoiding voice identity shifts when the script's emotion cue
changes. Qwen3-TTS Base has no separate emotion instruction input, so line
emotion is conveyed through the text and punctuation rather than by changing
the reference voice. Emotion fields remain free-form for script annotation.

## Output layout

Zero-padded numbers throughout (`book_01`, `chapter_01`):

```
output/
  series/
    bible.json        # series bible (characters, world, rules)
    arc.json          # multi-book arc plan
    voices.json       # voice assignments for TTS
    finalized_book_01.json  # per-book finalization receipt
  book_01/
    outline.json      # per-book outline
    title.json        # LLM-generated book title
    chapters/
      chapter_01.md
    scripts/
      chapter_01.script.json
    audio/            # per-chapter MP3s
  book_02/ ...
final/
  <book-title-slug>/  # one folder per book, named after the LLM-generated title
    chapter_01.mp3
```

`final/<book-title-slug>/` holds the final product: the per-chapter MP3s,
one folder per book. Per-book finalization: when a book's audio is done,
its chapter MP3s are moved to `final/<book-title-slug>/`, its
`output/book_XX/` work tree is deleted and its state reset — only
`output/state.json` and `output/series/` remain (plus the receipt
`output/series/finalized_book_XX.json`). Resume still works: a rerun
after finalization does not redo the book.

## Resume behaviour

Every step saves its artifact atomically and records completion in the
run-state file. Rerunning the pipeline re-scans the output tree and
resumes at the first incomplete step. A step whose artifact exists but is invalid fails
the run with an actionable error naming the file (delete the
artifact and its state.json entry to redo the step); it is not
silently retried.

## Configuration

Edit `storyai/config.yaml`:

| Key                | Meaning                                    |
|--------------------|--------------------------------------------|
| `premise`          | One-paragraph premise for the series       |
| `genre`            | Genre label                                |
| `tone`             | Narrative tone                             |
| `audience`         | Target audience                            |
| `num_books`        | Books in the series (positive int)         |
| `chapters_per_book`| Chapters per book (positive int)           |
| `words_per_chapter`| Target words per chapter (positive int)    |
| `pov`              | Point of view                              |
| `llm_model_path`   | Local GGUF model file                      |
| `llm_context_size` | Model context window                       | `12288` |
| `llm_gpu_layers`   | GPU layers (`-1` = all; `0` = CPU)         |
| `avoid_phrases`    | *(optional)* style rules the writer avoids |

## Setup

See **`INSTALL.md`** for the full local setup guide (requirements,
install, configuration, first-run smoke test, troubleshooting).
The short version:

```
python -m venv .venv
.venv\Scripts\activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
# For Qwen3-TTS on an NVIDIA GPU, install CUDA-enabled PyTorch:
python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
```

Qwen3-TTS automatically uses CUDA when available. Verify it with
`python -c "import torch; print(torch.cuda.is_available())"`.

`requirements.txt` is the dependency floor. For a reproducible,
hash-pinned install, use the lockfile instead:

```
pip install --require-hashes -r requirements.lock.txt
```

Make sure `ffmpeg` is on `PATH` before the audio phase.

## CLI usage

Run the pipeline as a module: `python -m storyai.main [global flags] <command>`.

The `run` and `audio` commands automatically open a live, read-only progress
dashboard in your browser. The localhost URL is also printed in the terminal.

On Windows, double-click [`run_storyai.bat`](run_storyai.bat) in the project
folder to start or resume the main series with the dashboard. It uses the
project's `.venv` and `storyai/config.yaml`.

```
python -m storyai.main run
python -m storyai.main --config storyai/config.yaml run
```

Global flag (accepted before the subcommand):

- `--config PATH` — config YAML path (default: `storyai/config.yaml`).

Subcommands:

- `run` — run the full pipeline (writing + audio).
  - `--export {m4b,mp3}` — legacy, no effect (the combined audiobook
    file was removed; the per-chapter MP3s in `final/<title>/` are the
    final product).
- `write` — write one chapter from a beats file.
  - `--beats PATH` — beats YAML file (required).
  - `--book N` — book number (default: 1).
  - `--chapter N` — chapter number (default: 1).
- `status` — show step status (done/pending per pipeline step).
- `audio` — run only the audio phase (no LLM calls).
  - `--export {m4b,mp3}` — legacy, no effect (the combined audiobook
    file was removed; the per-chapter MP3s in `final/<title>/` are the
    final product).
- `ping` — send a trivial prompt to the LLM and print the reply.

The dashboard refreshes automatically while the command is running. It is
read-only and listens on localhost only.

Errors are printed to `stderr` as `error: <message>` and the CLI exits
with a non-zero status (1); on success it exits 0.

## Milestone 1 smoke test

Manual check that the configured GGUF loads and answers a prompt:

1. Set `llm_model_path` to the GGUF, `llm_context_size` to the requested
   context, and `llm_gpu_layers: -1` to offload all model layers.
2. Run the ping command:

   ```
   .venv\Scripts\python.exe -m storyai.main --config storyai/config.yaml ping
   ```

Success = the model's reply text is printed. If retries become a problem
for JSON-producing calls, grammar-constrained decoding is the documented
fallback.

## Qwen3-TTS (default engine)

`Qwen3TtsEngine` uses the VoiceDesign model to create one neutral baseline
reference for each character, then uses the Base clone model to synthesize all
of that character's lines from the same clip. This follows Qwen3-TTS's
VoiceDesign plus voice-clone workflow while keeping each speaker's timbre
consistent. The Base clone API does not accept a natural-language emotion
instruction, so explicit line emotion cues do not independently control
prosody; Qwen can still infer delivery from the line itself. Reference clips
are cached under `output/series/voices/` and reused across books and reruns.
Install the engine with `pip install qwen-tts`
(its models download from Hugging Face on first run); if the package is
missing, synthesis fails with an actionable `RuntimeError` naming the
install command.

## Notes

- Grammar-constrained decoding (e.g. guided JSON generation) is a
  **fallback only**; v1 relies on retry-based JSON validation: each
  JSON-producing call is parsed and schema-checked, and failed calls are
  retried a bounded number of times before the step fails.
- Tests: `python -m pytest tests/ -v`.
