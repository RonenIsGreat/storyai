# StoryAI

Two-phase local LLM series writer + audiobook pipeline, built around a
persistent state model: every step writes its artifact **atomically**
(write temp file, then `os.replace`) and records completion in a
run-state file, so **resume = re-scan of completed artifacts**.

## The two phases

1. **Writing phase** — run with **KoboldCpp open** (it exposes an
   OpenAI-compatible `/v1/chat/completions` endpoint at `llm_url`).
   Flow: premise → series bible (`bible.json`) → arc plan (`arc.json`)
   → per-book outline (`outline.json`) → book title (LLM-generated,
   `book_XX/title.json`; used for the spoken announcement at book
   start and the final folder name) → speaker-tagged, emotion-tagged scene blocks
   (`chapters/chapter_NN.blocks.json`) → chapter Markdown and a TTS script
   (`scripts/chapter_NN.script.json`) rendered from the same blocks.
   Dialogue speakers are assigned while each scene is written; no later
   speaker-inference pass is used.
2. **Audio phase** — run with **KoboldCpp closed**, so the TTS model
   never shares GPU memory with the LLM. Flow: TTS script → per-line audio →
   per-chapter loudness-normalized MP3 via `ffmpeg` (subprocess; no
   ffmpeg-python). The narrator speaks a short announcement at book
   start (the LLM-generated book title, and "Book N." for books after
   the first) and at each chapter start (the chapter number, e.g.
   "Chapter one."); these are prepended in memory to the TTS script
   before synthesis — the on-disk script file is unchanged.

TTS v1 uses the **Qwen3-TTS** engine by default
(`tts_engine: qwen3tts`); **Kokoro** (preset voice list) remains
available as the alternative engine (`tts_engine: kokoro`).
Qwen3-TTS creates and caches an emotion-specific reference clip as needed
for each character, then clones each script segment from the matching
speaker/emotion reference. Supported scene emotions include neutral, happy,
sad, angry, afraid, excited, sarcastic, curious, disgusted, and embarrassed.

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
| `llm_url`          | Local LLM endpoint, `http(s)://...`        |
| `tts_engine`       | `qwen3tts` (default) or `kokoro`           |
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
- `audio` — run only the audio phase (no LLM calls; KoboldCpp may be closed).
  - `--export {m4b,mp3}` — legacy, no effect (the combined audiobook
    file was removed; the per-chapter MP3s in `final/<title>/` are the
    final product).
- `ping` — send a trivial prompt to the LLM and print the reply.

The dashboard refreshes automatically while the command is running. It is
read-only and listens on localhost only.

Errors are printed to `stderr` as `error: <message>` and the CLI exits
with a non-zero status (1); on success it exits 0.

## Milestone 1 smoke test

Manual check that one real prompt round-trips against a live KoboldCpp:

1. Start KoboldCpp with your model so it serves the OpenAI-compatible
   endpoint on port 5001 (e.g. `koboldcpp.exe -m model.gguf --port 5001`).
2. Make sure `storyai/config.yaml` has `llm_url: http://localhost:5001/v1`
   (the `/v1` root; the client appends `/chat/completions` itself).
3. Send one prompt and get text back:

   ```
   .venv\Scripts\python.exe -c "from storyai.llm import LLMClient; print(LLMClient('http://localhost:5001/v1').complete('Say hello'))"
   ```

   (The same round-trip is available as a CLI subcommand:
   `python -m storyai.main --config storyai/config.yaml ping`.)

Success = the model's reply text is printed. If retries become a problem
for JSON-producing calls, grammar-constrained decoding is the documented
fallback.

## Qwen3-TTS (default engine)

`tts_engine: qwen3tts` (the default) selects the `Qwen3TtsEngine`, which
implements the same `TtsEngine` interface via the **VoiceDesign
reference-clip flow**: for each character, one short reference clip is
designed from the bible's voice description (by the VoiceDesign model),
and every line is then synthesized against that character's reference
clip (by the Base clone model) — per-character bespoke voices instead of
matching a fixed preset. Reference clips are cached under
`output/series/voices/`, so they are designed once and reused across
books and reruns. Install the engine with `pip install qwen-tts`
(its models download from Hugging Face on first run); if the package is
missing, synthesis fails with an actionable `RuntimeError` naming the
install command. Set `tts_engine: kokoro` to switch to the Kokoro
preset-matching engine instead.

## Notes

- Grammar-constrained decoding (e.g. guided JSON generation) is a
  **fallback only**; v1 relies on retry-based JSON validation: each
  JSON-producing call is parsed and schema-checked, and failed calls are
  retried a bounded number of times before the step fails.
- Tests: `python -m pytest tests/ -v`.
