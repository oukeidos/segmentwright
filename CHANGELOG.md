# Changelog

## [Unreleased]
- Join detached punctuation to neighboring text within a chunk before alignment.
  Report the chunk and, when known, the affected lines on alignment failures.
- Record reasons for moving or keeping candidate subtitle starts in `final_assembly.json`.
- Added a shared onset check to `--repair` for subtitles whose first alignment unit
  spans a pause. Corrections are recorded in `final_assembly.json`.
- Exposed the original Cohere and Nemotron alignment units in `LineSpan.token_spans` and
  `alignment.json`, with timestamps in source seconds.
- Fixed Japanese Cohere alignment for characters encoded as multiple byte tokens.
  Update the isolated Cohere worker using `requirements-cohere.txt` as described in the README.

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
