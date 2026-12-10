# StoryAI

Two-phase local LLM series writer + audiobook pipeline, built around a
persistent state model: every step writes its artifact **atomically**
(write temp file, then `os.replace`) and records completion in a
run-state file, so **resume = re-scan of completed artifacts**.

## The two phases

1. **Writing phase** — StoryAI loads the configured GGUF model in-process
   with llama.cpp and offloads its layers to the GPU.
   - **Series:** premise → series bible (`bible.json`: world, rules,
     characters with aliases, personality and speech style) → a sample
     of the narration voice (`voice_sample.md`, used in every scene
     prompt) → arc plan
     (`arc.json`: per book goal, climax, change, clues revealed and
     questions kept open).
   - **Book** (with `book_length` set): book plan (`book_plan.json`:
     synopsis, act structure, reveals, subplots) → outline draft
     (`outline_draft.json`) → an editor pass critiques it and a revision
     fixes what it found (`outline.json`). The planner picks the number of
     chapters and each chapter's length, purpose, type and end hook; the
     lengths are fitted to the book's word budget, and only chapter counts
     that can reach the budget within `book_length.tolerance` are
     accepted. While the book is written, if the chapters so far plus the
     remaining targets run more than `tolerance` over the budget, the
     remaining chapters' targets are scaled down. They are never raised:
     a chapter may end under target rather than pad (`outline.json`
     itself is not rewritten). Without `book_length`
     the fixed layout (`chapters_per_book` × `words_per_chapter`) is used.
     Then the book title (`title.json`).
   - **Chapter**, one at a time so each uses what really happened so far:
     scene cards (`chapters/chapter_NN.plan.json`: scene or sequel, goal,
     opposition, turn, characters, interiority, length, ending) →
     each scene drafted as **plain prose** with an inline speaker marker
     before every spoken line (`[Sarah] "Move," she said.`) → markers parsed
     in code into speaker-tagged blocks (unmarked lines: the prose's own
     dialogue tags, then a small labelling call, then the narrator) →
     scene review (`avoid_patterns`, dialogue share, runs of thought
     sentences, repeated feelings, phrases repeated within the scene or
     from earlier chapters, length, plus an editor whose every issue must
     quote the draft) and at most `review.max_revisions` revisions → a cut
     pass that deletes padding sentences an editor names → an
     emotion and intensity for every line → chapter Markdown and TTS
     script (`scripts/chapter_NN.script.json`) rendered from the same
     blocks (`chapters/chapter_NN.blocks.json`, which also keeps each
     scene's marked-up prose and review notes) → the **chapter review
     cycle**: a continuity audit against the ledger as it stood before the
     chapter (locations, items, injuries, who knows what) that rewrites
     contradicting scenes, then a score; below `review.chapter_min_score`
     the weakest scene is redrafted (up to `review.chapter_redrafts`
     times; `chapter_NN.post.json`) → chapter summary → the
     chapter is folded into the continuity ledger (`ledger_chNN.json`:
     locations, knowledge, injuries, items, relationships, open threads,
     jokes and images already used, each character's current state, clues
     revealed and set-ups still waiting for a payoff) before the next
     chapter is planned. Each character's current state (including what
     they know) is added to their card in the scene prompt.
   - **Long memory.** Every scene is recorded in `series/scene_index.json`;
     each new scene prompt gets the `planning.related_scenes` most related
     earlier scenes from any book (shared characters, place, keywords). The
     book's overused 4-word phrases are listed in each prompt as ones not
     to use again.
   - **Promise schedule.** Arc set-ups and the ledger's open threads get IDs
     in `series/threads.json`. Each chapter plan sees them, and its scene
     cards name the IDs they advance or resolve; threads untouched for
     `planning.thread_max_age` chapters, set-ups due in this book's last
     two chapters, and every open thread in the series' last two chapters
     must be picked up.
   - **Book review cycle.** After every chapter of a book is written and
     before its summary and audio, a book editor reads each chapter's
     summary, scenes and metrics and asks for up to
     `review.book_revision_max_fixes` single-scene rewrites that keep every
     event and fact (`book_review.json`).
   - Every review step keeps a change only if the scene fails no more
     checks than before, and each step is recorded so a resumed run does
     not repeat it.
   - The arc lists **set-ups** each book plants and the later book where
     each pays off; book plans and outlines are told what to plant and
     what is due, the outline editor checks it, and the last book must
     resolve everything.
   - Every guess about who speaks an unmarked line (a dialogue tag, the
     paragraph's only actor, the labelling call, the narrator default), and
     every marker a dialogue tag overrode, is written to
     `output/progress.log` as an `event=speaker` line.
2. **Audio phase** — StoryAI releases the GGUF before loading Qwen3-TTS,
   so the models do not share GPU memory. Flow: TTS script → per-line audio →
   per-chapter loudness-normalized MP3 via `ffmpeg` (subprocess; no
   ffmpeg-python). The narrator speaks a short announcement at book
   start (the LLM-generated book title, and "Book N." for books after
   the first) and at each chapter start (the chapter number, e.g.
   "Chapter one."); these are prepended in memory to the TTS script
   before synthesis — the on-disk script file is unchanged.

Audio synthesis uses **Qwen3-TTS**. Each character has a neutral identity
reference clip (VoiceDesign) and an **emotion voice bank**: Qwen3-TTS Base
has no emotion instruction, but it copies the delivery of the clip it
clones from, so for each emotion in `tts.emotions` VoiceDesign renders
`tts.candidates_per_emotion` candidate clips and the one whose speaker
embedding (Qwen's own speaker encoder) is closest to the neutral clip is
kept, if it passes `tts.identity_threshold`; otherwise that emotion uses
the neutral clip, so a character never drifts into a different voice.
Each line is cloned from the clip for its speaker and emotion. Pauses
shorten in heated exchanges and lengthen after sad lines, and a line whose
audio length is far off its text is regenerated once from the neutral
clip. Scene changes get a 0.9 s pause, new paragraphs 0.55 s and lines
within a paragraph 0.3 s; with `tts.emotion_pauses` the shorter pauses
shrink in heated exchanges and grow after sad lines. Whispered and
shouted lines are made a little quieter or louder (`tts.whisper_gain_db`,
`tts.shout_gain_db`). Emotion clips that fell back to neutral and
regenerated lines are logged to `output/progress.log`.
`python -m storyai.main voices` renders every character in every
emotion to `output/series/voices/preview/` for an optional listen.

## Output layout

Zero-padded numbers throughout (`book_01`, `chapter_01`):

```
output/
  series/
    bible.json        # series bible (characters, world, rules)
    voice_sample.md   # generated narration voice sample
    scene_index.json  # every scene so far (long memory across books)
    threads.json      # open threads and set-ups with IDs (promise schedule)
    arc.json          # multi-book arc plan
    series.json       # the series name
    voices.json       # voice assignments for TTS
    voices/           # neutral clips + <character>/<emotion>.wav bank
    finalized_book_01.json  # per-book finalization receipt
    book_01_summary.md      # kept by finalize: the next book is planned from it
    book_01_ledger.json     # kept by finalize: the next book starts from it
  book_01/
    book_plan.json    # synopsis + acts (adaptive planning)
    outline_draft.json
    outline.json      # per-book outline (reviewed)
    title.json        # LLM-generated book title, cover scene and blurb
    ledger_ch01.json  # continuity ledger after each chapter
    book_review.json  # whole-book review and the rewrites it made
    chapters/
      chapter_01.plan.json    # scene cards
      chapter_01.blocks.json  # tagged blocks, prose, review notes
      chapter_01.post.json    # chapter audit and quality-bar rounds
      chapter_01.md
    scripts/
      chapter_01.script.json
    audio/            # per-chapter MP3s
    cover.jpg         # the book cover (moved to final/ with the book)
  book_02/ ...
final/
  <Author>/             # config `author`, e.g. Ronen Rossin
    <Series>/           # the series name (planner's choice or `series_title`)
      Book 1 - <Title>/ # one folder per book (Audiobookshelf layout)
        01 - <Chapter title>.mp3   # tagged MP3s, cover embedded
        02 - <Chapter title>.mp3
        <Title>.md      # the whole book as text
        <Title>.epub    # the e-book (Audiobookshelf shows it as the book's ebook)
        report.md       # run report: what was skipped or worked around, chapter metrics
        cover.jpg       # the book cover (also embedded in every MP3)
        desc.txt        # back-cover description (no spoilers)
        reader.txt      # narrator
        metadata.opf    # title, author, narrator, series + number, genre
```

`final/` holds the finished audiobooks, laid out the way
[Audiobookshelf](https://www.audiobookshelf.org/) expects:
`<Author>/<Series>/Book N - <Title>/`. Copy (or point a library at) the
`final/` folder and Audiobookshelf picks up the author, series, book
number, title, narrator, description, genre, cover and chapter order.
Every chapter MP3 carries ID3 tags: title `Chapter N: <chapter title>`,
album = book title, artist and album artist = author, composer =
narrator, track `N/total`, and `series` / `series-part`. A single-book
run (`num_books: 1`) has no series folder: `<Author>/<Title>/`.

Per-book finalization: when a book's audio is done, its cover is made
and the book is written to `final/` with its text (Markdown and EPUB) and
its run report; its `output/book_XX/` work tree is zipped to
`output/archive/book_XX.zip` (everything but the audio: plans, chapters,
reviews, TTS scripts) and then deleted, and its state reset — only
`output/state.json`, `output/series/` and `output/archive/` remain (plus
the receipt `output/series/finalized_book_XX.json`). Resume still works: a rerun
after finalization does not redo the book.

### Covers

Each book gets a square 1600px `cover.jpg` with the series and book
number, the title and the author. With `cover.style: ai` (default) the
art is painted by Stable Diffusion XL on your GPU from a scene the
planner describes for the book (`cover_art` in `title.json`); this needs
`pip install diffusers accelerate` and downloads the model once (~7 GB).
If that is not installed or fails, a designed cover (colour gradient,
light and glow, generated from the title) is used instead, so a book
always has a cover. `cover.style: text` always uses the designed cover;
`cover.enabled: false` makes none. A trial run makes the cover too, so
you can check it early: `output/book_01/cover.jpg`. To redo a cover,
delete that file before the book is finalized.

## Unattended runs

The pipeline is built to finish a whole series without anyone watching:

- **Start-of-run check.** `run` and `audio` first check the model file,
  llama-cpp-python, CUDA, `qwen-tts`, `ffmpeg` and free disk space (at
  least 10 GB), and stop at once listing every problem, instead of failing
  in the audio phase after a book has been written. A trial section, a
  missing `diffusers` (painted covers) and low disk space are warnings.
- **Prompts always fit the context.** Prompt sizes are counted with the
  model's own tokenizer. The continuity ledger is shown to the model as a
  view that fits a budget (newest facts kept, threads kept longest, one
  state per character); the stored ledger keeps everything. Scene prompts
  show the last 5 chapter summaries in full and older ones shortened, and
  when a prompt would still leave too little room for the scene and its
  revision, related scenes, older summaries and the voice sample are left
  out step by step (`event=context`). A scene that still reaches the limit
  is kept up to its last full sentence (`event=truncated`).
- **JSON is grammar-constrained.** JSON steps use llama.cpp's JSON grammar
  (`response_format`), and each retry runs a little warmer so it does not
  repeat the same mistake.
- **Failures fall back instead of stopping.** A failed ledger update keeps
  the previous facts; a failed chapter summary is built from the scene
  plan; a failed book summary joins the chapter summaries; a failed chapter
  plan is retried with less context; a failed outline review or scene
  revision keeps the draft. Each is logged as `event=fallback`.
- **Refusal check.** A draft or rewrite that is a refusal ("I can't write
  that scene") or carries notes to the reader ("Here is the revised
  scene:", "Let me know if you'd like changes") is rejected and redrafted
  (`event=refusal`). Spoken lines and ordinary first-person narration
  ("I can't do this") are not flagged. A model that quietly writes a tamer
  joke cannot be detected; read a trial to judge that.
- **Run report.** Each book gets `report.md` (in its library folder, and
  `output/series/report_book_XX.md`/`.json`): every step that was skipped
  or worked around, per-chapter metrics and scores, the book editor's
  rewrites and the threads still open. The dashboard's **Run health**
  panel shows the same counts live, per book, with the latest issues.

## A second model as reviewer

A model reviewing its own writing tends to go easy on it. With
`review_model_path` set, a second model does the reviewing (scene
critiques, the cut pass, the continuity audit, chapter scores, the outline
review and the book review) and the writer keeps drafting, revising,
summarizing and the ledger.

Two models do not fit on a 16 GB GPU together, so they take turns: only one
is loaded at a time. Each chapter is drafted first, then the reviewer cuts
and critiques every scene, then the writer revises the scenes that need it
and labels emotions, then the reviewer audits and scores the chapter. That
is about four model switches per chapter, a few seconds each when the GGUF
files stay in the system's file cache. Each scene's stage is saved, so a
resumed run picks up at the right scene and batch. `ping` checks both
models.

```yaml
llm_model_path: "C:/AI/Models/gemma-4-26B-A4B-it-IQ4_XS.gguf"
review_model_path: "C:/AI/Models/Mistral-Small-3.2-24B-Instruct-2506-IQ4_XS.gguf"
```

### Model bake-off

To compare writer models, give each one its own config file and output
folder and run the same trial:

```powershell
copy config.yaml bake-gemma26b.yaml   # then change llm_model_path in the copy
python -m storyai.main --config config.yaml        --output bake/gemma12b run --chapters 3
python -m storyai.main --config bake-gemma26b.yaml --output bake/gemma26b run --chapters 3
python -m storyai.main --config bake-mistral.yaml  --output bake/mistral  run --chapters 3
python -m storyai.metrics bake/gemma26b/output/book_01/chapters --config bake-gemma26b.yaml
```

Then read the chapters, listen to the MP3s and compare each folder's
`output/book_01/report.md`. The series bible and plan are generated per
folder, so each trial is a different story with the same premise; judge
the prose, not the plot.

## Resume behaviour

Every step saves its artifact atomically and records completion in the
run-state file. Rerunning the pipeline re-scans the output tree and
resumes at the first incomplete step. A step whose artifact exists but is invalid fails
the run with an actionable error naming the file (delete the
artifact and its state.json entry to redo the step); it is not
silently retried.

## Configuration

Edit `config.yaml`:

| Key                | Meaning                                    |
|--------------------|--------------------------------------------|
| `premise`          | One-paragraph premise for the series       |
| `genre`            | Genre label                                |
| `tone`             | Narrative tone                             |
| `audience`         | Target audience                            |
| `num_books`        | Books in the series (positive int)         |
| `author`           | *(optional)* author name for the folders, tags and OPF (default `StoryAI`) |
| `narrator`         | *(optional)* narrator name (default `StoryAI`) |
| `series_title`     | *(optional)* series name; left out, the planner names the series (or book 1's title is used) |
| `cover`            | *(optional)* `enabled` (true), `style` (`ai` or `text`), `model` (SDXL base), `steps` (30): see *Covers* |
| `book_length`      | Adaptive planning: `target_words` per book, `per_book` overrides, `chapters: {min, max}`, `chapter_words: {min, typical, max}`, `tolerance` (0.10: how far a book may run from its budget; chapter counts must fit it, and a book running over it gets shorter later chapters) |
| `chapters_per_book`| Fixed layout only (no `book_length`): chapters per book |
| `words_per_chapter`| Fixed layout only: target words per chapter |
| `pov`              | Point of view                              |
| `llm_model_path`   | Local GGUF model file                      |
| `llm_context_size` | Model context window (default `12288`)     |
| `llm_gpu_layers`   | GPU layers (`-1` = all; `0` = CPU)         |
| `review_model_path` | *(optional)* a second GGUF that reviews: scene critiques, the cut pass, the continuity audit, chapter scores, the outline review and the book review. See *A second model as reviewer* |
| `review_context_size`, `review_gpu_layers` | *(optional)* the reviewer's context and GPU layers (default: the writer's) |
| `avoid_phrases`    | *(optional, not needed)* exact phrases to ban; repeated phrases are already found and flagged automatically |
| `tense`            | *(optional)* narrative tense (default `past tense`) |
| `voice_sample`     | *(optional)* a sample of the narration voice put into every scene prompt as an example to match. Left out (or `auto`), it is written once per series from the POV, tone and the narrator's bible card, checked like a scene (retried up to twice) and saved to `output/series/voice_sample.md`. Your own text (up to 400 words) overrides it; `off` uses none |
| `interiority`      | *(optional)* `light`, `medium` or `heavy`: how much inner thought scene plans allow (`light` never allows a long reflection) |
| `avoid_patterns`   | *(optional)* extra review checks: `name: {pattern: <regex>, max_per_1k: <n>}` on narration; `filter_words` / `similes` replace the built-in ones |
| `trial`            | *(optional)* `chapters` (0 = off), `audio` (true): see *Trial runs* below |
| `dialogue_share`   | *(optional)* target share of spoken words, 0–0.9 (default `0.35`) |
| `sampling`         | *(optional)* scene drafting: `temperature` (0.8), `min_p` (0.05), `repeat_penalty` (1.05), `dry_multiplier` (0 = off; used only if your llama-cpp-python supports DRY); `plan: {temperature: 0.7, min_p: 0.05}` for bible, arc, book plan, outlines and scene plans; `json: {temperature: 0.2}` for critiques and ledger updates |
| `planning`         | *(optional)* `outline_review` (true): critique and revise each outline; `related_scenes` (3; 0 = off): earlier scenes shown to each new scene; `thread_max_age` (8; 0 = off): chapters a thread may go untouched |
| `review`           | *(optional)* `enabled` (true), `max_revisions` (1), `llm_critique` (true), `min_scene_dialogue` (0.20), `filter_max_per_1k` (3.0), `simile_max_per_1k` (2.5), `thought_run_max` (3; 0 = off), `feeling_repeat_max` (2; 0 = off), `cross_chapter_repeats` (true), `cut_pass` (true), `cut_max_share` (0.15), `chapter_min_score` (6; 0 = off), `chapter_redrafts` (2), `continuity_audit` (true), `book_revision` (true), `book_revision_max_fixes` (4) |
| `tts`              | *(optional)* `label_emotions` (true), `emotions`, `narration_emotions` (neutral, tense, amused), `candidates_per_emotion` (4), `identity_threshold` (0.70), `low_intensity` (`emotion` or `neutral`), `emotion_pauses` (true), `whisper_gain_db` (-4), `shout_gain_db` (3) |

The bible prompt also asks for each character's `aliases`, `personality`,
`speech_style`, `want`, `need`, `secret` and `relationships`; the scene
writer gets these as character cards (the `voice_description` is only for
TTS).

## Trial runs

To check quality without waiting for a whole book, set `trial` in the
config (or pass `run --chapters N`):

```yaml
trial:
  chapters: 3     # write only the first 3 chapters of book 1
  audio: true     # false = stop after writing
```

A trial plans the series and all of book 1 (book plan, outline, title:
a handful of calls), then writes chapters 1..N one at a time, voices them
if `audio` is true, and stops without summarizing or finalizing the book.
It prints where the chapters and MP3s are and how to measure them. The
dashboard shows each chapter's dialogue share, filter and simile rates,
banned-phrase hits, thought runs, revisions and speaker guesses as soon as
it is written.

Continuing reuses everything already done (no LLM or TTS calls for it):

- more chapters: raise `trial.chapters` or run `run --chapters 6`;
- voice a writing-only trial: `python -m storyai.main audio` (it voices the
  trial chapters);
- the whole series: delete the `trial` section, or run `run --full`.

## Prose metrics

Measure dialogue share, filter phrases (*I felt*, *I saw*…), similes,
avoid-phrase hits (with variants), `avoid_patterns`, runs of thought
sentences and repeated phrases for any chapters, with no LLM calls:

```
python -m storyai.metrics output/book_01/chapters --config config.yaml
```

For reference, the book 2 draft written before the prose-quality changes
measured 7.6% dialogue, 8.5 filter phrases, 3.3 *I felt* and 6.8 *like a*
per 1,000 words.

## Setup

### What you need

| Requirement | Why | Notes |
|---|---|---|
| **Python 3.11** | Interpreter + venv | Recommended for the Qwen3-TTS and PyTorch stack |
| **An NVIDIA GPU** (CUDA) | Writing model and Qwen3-TTS | 16 GB VRAM runs a 12B Q6_K GGUF at a 12k context |
| **ffmpeg** on `PATH` | Per-chapter MP3 encode, tags and cover | Used via subprocess (no `ffmpeg-python`). Check with `ffmpeg -version` |
| **A GGUF model** | The writer | Set `llm_model_path`, e.g. `C:/AI/Models/gemma-4-12B-it-Q6_K.gguf` |

PyYAML, rich, Pillow, llama-cpp-python and Qwen3-TTS are installed by pip.
Painted covers also need `diffusers` and `accelerate` (optional; without
them every book gets a designed cover).

### Install

From the project folder:

```powershell
py -3.11 -m venv .venv        # Windows (Linux/macOS: python3.11 -m venv .venv)
.venv\Scripts\activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
# NVIDIA GPU: CUDA-enabled PyTorch (needed for Qwen3-TTS on the GPU)
python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
# Optional: painted book covers (cover.style: ai) with Stable Diffusion XL
pip install diffusers accelerate
```

`requirements.txt` is the dependency floor and selects the llama.cpp CUDA
12.5 wheel. A hash-pinned `requirements.lock.txt` is planned but does not
exist yet; once it does, install with
`pip install --require-hashes -r requirements.lock.txt`.

### Check the GPU, the model and the install

```powershell
# Both should print True
python -c "import torch, llama_cpp; print('CUDA:', torch.cuda.is_available(), '| llama.cpp GPU offload:', llama_cpp.llama_supports_gpu_offload())"
# The configured GGUF loads and answers (prints the model's reply)
python -m storyai.main --config config.yaml ping
# The test suite
python -m pytest tests/ -q
```

Qwen3-TTS uses CUDA automatically when PyTorch can see it; otherwise it
warns and falls back to the CPU. Keep the NVIDIA driver current; see
[PyTorch's install selector](https://pytorch.org/get-started/locally/) for
the supported CUDA wheels. Every `run` also checks the machine first (see
*Unattended runs*).

### First run

`config.yaml` ships with `trial: {chapters: 3, audio: true}`: the run plans
book 1, writes and voices its first three chapters and stops, so you can
read, listen and check the report before the full series. `run --chapters 1`
is the quickest end-to-end smoke test; `run --full` (or deleting the
`trial` section) runs the whole series.

## CLI usage

Run the pipeline as a module: `python -m storyai.main [global flags] <command>`.

The `run` and `audio` commands automatically open a live, read-only progress
dashboard in your browser. The localhost URL is also printed in the terminal.

On Windows, double-click [`run_storyai.bat`](run_storyai.bat) in the project
folder to start or resume the main series with the dashboard. It uses the
project's `.venv` and `config.yaml`.

```
python -m storyai.main run
python -m storyai.main --config config.yaml run
```

Global flag (accepted before the subcommand):

- `--config PATH` — config YAML path (default: `config.yaml`).
- `--output DIR` — folder that holds `output/` and `final/` (default: the
  current folder). Give each model its own folder for a bake-off.

Subcommands:

- `run` — run the full pipeline (writing + audio).
  - `--chapters N` — trial run: plan book 1, write and voice only its
    first N chapters (overrides `trial.chapters`).
  - `--no-audio` — trial run: stop after writing.
  - `--full` — ignore the config's `trial` section and run the whole
    series.
  - `--export {m4b,mp3}` — legacy, no effect (the combined audiobook
    file was removed; the chapter MP3s in `final/<Author>/<Series>/Book N - <Title>/`
    are the final product).
- `write` — write one chapter from a beats file.
  - `--beats PATH` — beats YAML file (required).
  - `--book N` — book number (default: 1).
  - `--chapter N` — chapter number (default: 1).
- `status` — show step status (done/pending per pipeline step).
- `audio` — run only the audio phase (no LLM calls). With a `trial`
  section it voices the trial chapters of book 1.
  - `--chapters N` — voice only the first N chapters of book 1.
  - `--export {m4b,mp3}` — legacy, no effect (the combined audiobook
    file was removed; the chapter MP3s in `final/<Author>/<Series>/Book N - <Title>/`
    are the final product).
- `ping` — send a trivial prompt to the LLM and print the reply.
- `voices` — render each character's clip for every emotion into
  `output/series/voices/preview/<character>.mp3` (optional listening check;
  the run never waits for it).

The dashboard shows (plus **Run health**, see *Unattended runs*):

- **Overall**: progress bars for the whole series (or the trial), the
  current book and the current item (planning, writing chapter N,
  reviewing the book, voicing chapter N), each with the time left and a
  "done around" clock time, plus the book's phases (plan, write, book
  review, audio) with chapter counts.
- **Current step**: what is happening right now (drafting scene 2 of 3,
  reviewing, cutting padding, checking continuity, scoring the chapter,
  rewriting a scene...), the step's own progress, the token rate, and the
  measured minutes per chapter for writing and for audio.
- **Chapter quality**: each written chapter's prose metrics.

ETAs come from measured speeds: seconds per target word for writing
(every review cycle included) and per written word for audio, learned as
the run goes and saved to `output/progress_stats.json`, so a resumed run
or the next book starts from real numbers. Until the first chapter is
written they are starting guesses, and the page says so. Work already on
disk counts as done when a run starts.

The dashboard refreshes every second while the command is running. It is
read-only and listens on localhost only.

Errors are printed to `stderr` as `error: <message>` and the CLI exits
with a non-zero status (1); on success it exits 0.

## Qwen3-TTS (default engine)

`Qwen3TtsEngine` uses the VoiceDesign model to create one neutral baseline
reference for each character, plus the per-emotion voice bank described
above, then uses the Base clone model to synthesize every line from the clip
for its speaker and emotion (each clip's clone prompt is built once and
reused). Clips are cached under `output/series/voices/` and reused across
books and reruns; an emotion whose candidates all failed the identity check
is recorded in `<emotion>.fallback.json` and not retried until the voice,
palette or threshold changes.
Install the engine with `pip install qwen-tts`
(its models download from Hugging Face on first run); if the package is
missing, synthesis fails with an actionable `RuntimeError` naming the
install command.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `the run cannot start:` followed by a list | The start-of-run check found missing pieces; fix each one listed (see *Setup*). |
| `llama-cpp-python was installed without GPU offload support` | Reinstall the CUDA wheel with `pip install -r requirements.txt` (see *Install*). |
| `GGUF model file not found` | Check `llm_model_path` in `config.yaml`. |
| `ffmpeg` not found | Install ffmpeg and put it on `PATH` (`ffmpeg -version`). |
| `qwen-tts is not installed` | `pip install qwen-tts`. |
| `error: ... is corrupt: ...` | An artifact on disk failed validation. Inspect or delete the named file **and** its `state.json` entry, then re-run. |
| `error: bible.json missing — run the writing phase first` | `audio` ran before the writing phase; use `run`. |
| `PermissionError [WinError 5]` on a random test | A Windows file-locking flake (antivirus on a `.tmp` file) in `atomic_write`; re-run the test. |

## Notes

- JSON-producing calls use llama.cpp's JSON grammar when the installed
  llama-cpp-python supports `response_format` (otherwise it is skipped
  with no error), and are still parsed and schema-checked, with bounded,
  progressively warmer retries that feed the error back.
- Tests: `python -m pytest tests/ -q`.
