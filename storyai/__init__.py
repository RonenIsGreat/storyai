"""StoryAI: two-phase local LLM series writer + audiobook pipeline.

Phase 1 (writing): premise -> series bible -> arc -> per-book outlines ->
Markdown chapters, driven by a local LLM (KoboldCpp, OpenAI-compatible).

Phase 2 (audio): chapters -> speaker-tagged TTS scripts -> per-line audio
-> assembled audiobooks (ffmpeg).

Every step writes its artifact atomically and records completion in a
run-state file, so rerunning resumes at the first incomplete step.
"""

__version__ = "0.1.0"
