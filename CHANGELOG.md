# Changelog

## Unreleased

- Install local Cohere and the default editor for all ten languages with [`./install`](docs/INSTALLATION.md). Use `--device cpu` for CPU or repeat `--language` to limit syntax packs. Setup verifies the installation.
- Add languages, local recognizers or editors with `segmentwright setup`. Run `segmentwright doctor` to check the installed environment. The `speech` extra replaces `ja`, which remains an alias.
- `models list`, `models status` and `models verify` now target the public models by default. `models install --external` and `models verify --external` alone cover shared audio only. Specify `ja-integrated` for the private Japanese bundle and add `--external` to include Kanaria and shared audio.
- Choose `--subtitle-style standard` (the existing default) or `--subtitle-style compact` for single-line cues up to four seconds long. Both the initial job and `render` accept individual layout overrides.
- Set line width, line count, reading speed and cue duration in `speech-syntax`. Use `--strict-cps` to enforce the reading speed limit.
- Save a reusable analysis with `--save-analysis FILE`. Run `segmentwright render FILE OUTPUT.srt` to try new layouts on the CPU without the recording or another model run.
- The new default `speech-syntax` editor uses public audio and syntax models for ten source languages. Run `segmentwright --list-asr` to check recognizer support. See the [speech and syntax guide](docs/SPEECH_SYNTAX.md) for CUDA (default) or CPU.
- Very dense chunks can now relax reading time while preserving speaker boundaries. The editor reports each relaxation.
- `--device cpu` runs local Cohere transcription and all default editor models on CPU. GPU upgrades need a CUDA build of UDMono in the separate `udmono-cuda` environment. Use `--speech-batch-size` to limit MOSS and Cohere verification memory.
- Subtitle jobs now write only the SRT by default. For speaker diagnostics with `speech-syntax` or `ja-classic`, pass `--artifacts DIR` and read `DIR/speakers.json`. Existing `.speakers.json` files alongside subtitles are left untouched. SRT dialogue markers still work without diagnostics.
- Use `--segmentation keep-lines` in place of `direct`, `llm` in place of `gemma` or `resegmentation`, and `ja-classic` in place of `integrated`. Rename `--integrated-model-dir` to `--ja-classic-model-dir` for the Japanese-only editor.
- Saved Japanese and English segmentation settings in environment variables and API key files no longer select an engine. Gemini now requests plain text by default for `speech-syntax` and `llm`. Transcription-only exports retain their previous defaults.
- Gemini cache entries use the new engine names. A job with an older cache may submit a fresh request. Use `--transcript FILE` to reuse saved text without another transcription charge.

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
