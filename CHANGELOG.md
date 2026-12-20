# Changelog

## Unreleased
- Move the Japanese boundary vocabulary and calibrated decoder settings into private bundle `ja-integrated` v1.0.2. [Install the new bundle](JAPANESE.md#install-the-private-model-bundle) to keep using the same 647-dimensional classifier.
- Delay early replies in Japanese integrated subtitles by splitting marked exchanges after a long pause when both captions remain readable and nearby speech stays covered.
- Reuse the Japanese audio runtime's UniDic dictionary for speaker edits. The MOSS overlay no longer needs a separate reading converter.
- Updated Japanese integrated segmentation to K+3H+J2 with full-source MOSS analysis, local Kanaria checks and joint timing. Existing installations need the [additional runtimes](JAPANESE.md#install-on-linux) and `models install --external`.
- Preserve supplied text and distinguish the final speaker marker from the two-line classifier vote. Check paired SRT and speaker JSON exports before replacing existing files.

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
