# Changelog

## [Unreleased]

- Removed the `granite`, `haas-ja`, `qwen-audio-3.1-asr-flash` and `qwen-3.8-omni-flash` ASR presets. Use `cohere` or Japanese-only `kanaria` for local transcription. For custom OpenRouter models, use `--asr openrouter --openrouter-model ID`.

## [0.8.1] - 2026-12-30

- Jobs now reject conflicts between input files, outputs and generated diagnostics before processing, even with `--overwrite`. Only one job can use an `--artifacts` directory at a time.
- Without `--overwrite`, subtitle generation and `render` now preserve files saved by another process while the job was running. The same protection applies to transcript JSON, speaker reports and saved analyses.
- Transcript and SRT exports now finish writing a temporary file before replacing an existing result. A failed write leaves the previous file intact.
- The desktop app now shows the failed stage, error details and recovery steps. Completed subtitle jobs show the cue count and review warnings, including a notice when no cues were generated.
- Fixed a crash in `speech-syntax` when a leading or trailing symbol lacked timing data at a potential speaker change.
- Imported transcript chunks now use numbered audio and diagnostic files to avoid filename collisions and length limits. Metadata retains each original chunk ID.
- Fixed an audio ordering error in Gemini and OpenRouter jobs with 1,001 or more chunks. The splitter now checks for missing segments and ignores files left by earlier runs.
- OpenRouter now rejects responses with missing or invalid transcript fields and skips older empty cache entries that lack evidence of silence.
- Gemini now pairs each built-in `--prompt-preset` with its matching `--response-format`. Setting either option selects the other. Conflicting choices stop the job before upload.
- If Gemini upload cleanup fails, Segmentwright retries deletion once and warns if it cannot confirm removal. The transcript or original transcription error is preserved.

## [0.8.0] - 2026-12-28

- `render` now requires speech analysis v2, first saved by Segmentwright 0.7.0. To use an analysis from 0.6.0, render it with 0.7.0 or run `--save-analysis` again with the original recording and transcript. Transcript JSON and matching ASR caches remain usable.
- Removed the `ja-classic` editor, its private bundle commands and the GiNZA worker. Use the default `speech-syntax` editor for Japanese. Kanaria and Haas-ja remain available for transcription.
- In source checkouts, use `--extra speech` in place of `--extra ja`. The shared audio and MOSS requirement files are now `requirements-speech-audio.txt` and `requirements-speech-moss.txt`.
- Added an optional English desktop app for generating SRT or transcript JSON with local recognizers, Gemini and OpenRouter presets. It can also import transcripts and adjust subtitle layout and timing. Run `segmentwright gui` after [installing the Qt bindings](README.md#desktop-app).
- Removed the beta label from local recognizer descriptions and new transcript metadata. Existing installations and compatible transcript caches remain usable.

## [0.7.0] - 2026-12-26

- `segmentwright` now requires both `--asr` and `--language` when transcribing audio, including with `--transcribe-only`. Add `--asr gemini --language ja` to scripts that relied on both previous defaults. Gemini sends audio to a remote service and may incur charges. With `--transcript FILE`, omit `--asr`. The file can still supply the language. `render` still uses the saved analysis.
- Removed the `segmentwright-scribe` command. Use `segmentwright input.wav output.json --transcribe-only --asr cohere --language en` for local transcription. Manage workers with `segmentwright models asr`.
- The default `speech-syntax` editor now uses Horizon Small for punctuation. Run `segmentwright setup` to download it. Add `--device cpu` on CPU-only machines.
- A global search replaces the draft-and-revise workflow. The editor scores all legal line breaks and keeps the lowest-cost layout for each text span under equivalent timing constraints. Dynamic programming then selects timed cues across the chunk.
- The editor now sets required speech boundaries and runs UDMono before building any cues. When local speaker evidence and the chunk-wide speaker sequence both favor a cue break, only the stronger penalty applies.
- A linear program adjusts cue start and end times together to reduce late starts and early cutoffs. It preserves line breaks, speaker markers and existing speech coverage while limiting overlap with neighboring speech.
- The editor reports per-cue reading time reductions and caps the combined reduction across two or three consecutive cues. Use `--strict-cps` to enforce the speed limit throughout. Saved analyses still render with their original layout engine.
- Fixed a crash in `speech-syntax` when a detected speaker change had no valid split point, such as when it fell inside a word. The engine keeps the word intact and reviews the turn without forcing a split.
- Fixed a crash in `speech-syntax` when rechecking speaker boundaries favored different word timings from the initial alignment.
- `--asr gemini` now uses `gemini-4-helium` by default. To keep using Hydrogen, pass `--gemini-model gemini-4-hydrogen`.
- Added [ModelScope](docs/INSTALLATION.md#model-download-source) as an optional download source for all ten `speech-syntax` languages, Cohere, Haas-ja and the built-in standalone aligners. Use `--model-source modelscope` with `./install` or `segmentwright setup`. Hugging Face remains the default.
- Local transcription now preserves spacing around decimals, abbreviations and punctuation when splitting Japanese and English text into lines.
- Cohere now recognizes accented words such as `café` in English repetition checks during transcription and audio rechecks.
- The first run after upgrading skips older English Cohere and Japanese or English Granite transcript caches. Subsequent runs reuse the new entries.

## [0.6.0] - 2026-12-25

- The default [`speech-syntax` engine](docs/SPEECH_SYNTAX.md) now aligns and splits transcripts locally in ten languages, using speaker changes and grammatical structure to place breaks.
- [`./install`](docs/INSTALLATION.md) sets up local Cohere transcription and subtitle generation on CUDA or CPU. Use `segmentwright setup` to add components and `segmentwright doctor` to verify them.
- Choose `standard` or single-line `compact` subtitles and adjust line width, line count, reading speed and cue duration.
- Save an analysis with `--save-analysis FILE` and use `segmentwright render` to generate other layouts without rerunning the models.
- Select [`keep-lines`, `llm` or `ja-classic`](docs/SEGMENTATION.md) with `--segmentation`. Saved language settings no longer select an engine.
- The CLI now reports progress by chunk and processing stage. Subtitle jobs write only the SRT by default. Use `--artifacts DIR` for speaker and timing diagnostics.

## [0.5.1] - 2026-12-21
- The CLI now shows progress through model loading, alignment, audio analysis and editing for Japanese integrated subtitles, along with elapsed time per stage and overall processing speed relative to real time.
- Japanese integrated segmentation now reduces peak GPU memory use by running audio alignment and text inference in separate passes, keeping only the required parts of Cohere on the GPU during alignment, and releasing unused GPU memory between audio chunks. The two passes use more temporary disk space.

## [0.5.0] - 2026-12-21
- Japanese integrated segmentation now rechecks the audio to improve speaker attribution, line breaks, and cue boundaries without changing the transcript. It also adjusts the timing of neighboring cues together so replies are less likely to appear too early and subtitles are less likely to disappear mid-speech.
- Japanese integrated exports now roll back changes to the speaker JSON file if replacing the SRT file fails.

## [0.4.0] - 2026-12-17
- Added Scribe transcription with five OpenRouter presets, custom audio models and four local workers.
- Added `--asr`, `--list-asr`, `models asr` and the `segmentwright-scribe` compatibility command.
- Reuse normalized audio and matching FireRedVAD results across transcription and alignment.
- Preserve Gemini and JSON input defaults, including `--gemini-model` and `--transcript FILE --segmentation direct`.
- Added a transcription-only dependency group and support for existing Scribe worker installations and caches.

## [0.3.1] - 2026-12-17
- Repair short or overly dense imported chunks for Japanese integrated segmentation and record the original boundaries.
- Share verified Cohere and Nemotron diarization weights with Segmentwright Scribe 0.7.1.

## [0.3.0] - 2026-12-17
- Replaced product presets with `--segmentation` and per-language defaults. Built-in transcription defaults to `direct` and imported transcripts to `gemma`.
- Added the Japanese integrated engine with verified private model installation, joint subtitle layout and timing, speaker metadata and optional SRT speaker markers (on by default).

## [0.2.2] - 2026-12-14
- Added `--transcribe-only` to export Gemini transcripts as reusable chunk JSON.

## [0.2.1] - 2026-12-12
- Fixed Japanese character alignment in Cohere and joined standalone punctuation to nearby text. Update the Cohere worker with `requirements-cohere.txt` as described in the README.
- Improved `--repair` for subtitles that start too early across all aligners. Diagnostics now include alignment timestamps, repair decisions and failure locations.

## [0.2.0] - 2026-12-12
- Made Cohere Transcribe 2.0 2B the default aligner, retained Parakeet as a legacy option, added experimental Nemotron Ultra V2 support, and added `--repair` / `--no-repair` to control Segmentwright’s timing corrections.

## [0.1.4] - 2026-11-15
- Changed the `quality-baseline` preset model from `gemini-3.8-flash` to `gemini-4-hydrogen`.

## [0.1.3] - 2026-10-22
- Changed the default Gemini model from `gemini-3.7-flash` to `gemini-3.8-flash` and updated related tests and documentation.
- Preserve existing line boundaries during local LLM resegmentation by default, with a CLI option to disable enforcement.

## [0.1.2] - 2026-09-01
- Updated Gemini product presets and removed `cheaper-candidate`.
- Switched audio decoding to TorchCodec while retaining supported Torchaudio forced alignment.

## [0.1.1] - 2026-08-20
- Replaced the fixed work-item limit with an optional retry-only budget that defaults to unlimited.

## [0.1.0] - 2026-06-10
- Initial release
