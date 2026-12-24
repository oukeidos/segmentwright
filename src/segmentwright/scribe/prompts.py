"""OpenRouter uses the common plain prompts and a distinct string-array JSON schema."""

from ..languages import LANGUAGES
from ..prompts import PLAIN_TRANSCRIPT_PROMPT_PRESET, get_prompt
from ..transcript import NO_SPEECH_BY_LANGUAGE

NO_SPEECH = NO_SPEECH_BY_LANGUAGE
PLAIN_PROMPTS = {
    code: get_prompt(PLAIN_TRANSCRIPT_PROMPT_PRESET, language=code) for code in LANGUAGES
}


def _subtitle_lines(name: str) -> str:
    return (
        f"Transcribe all spoken {name} into subtitle-style transcript lines, including brief "
        "narration, voice-over, and bridge speech between dialogue turns. Start a new line "
        f"when the speaker changes or may have changed. Also split long utterances at {name} "
        "punctuation and natural clause boundaries, especially after periods, commas, "
        "question marks, exclamation marks, or clear phrase endings. Keep each line short "
        "enough for video subtitles while preserving the spoken wording. Return only JSON "
        'with a "lines" array of strings, for example {"lines":["one transcript '
        'line","another transcript line"]}. Each string must contain exactly one transcript '
        "line. Do not add timestamps, translations, explanations, markdown, speaker labels, "
        f"or extra fields. If there is no spoken {name}, return exactly "
        '{"lines":[]}.'
    )


SUBTITLE_LINES_PROMPTS = {
    "ja": (
        "Transcribe all spoken Japanese into subtitle-style transcript lines, including brief "
        "narration, voice-over, and bridge lines between dialogue turns. Start a new line "
        "when the speaker changes or may have changed. Also split long utterances more "
        "aggressively at Japanese punctuation and natural clause boundaries, especially after "
        "。, 、, ？, ！, or clear phrase endings. Keep each line short enough for video subtitles "
        'while preserving the spoken wording. Return only JSON with a "lines" array of '
        'strings, for example {"lines":["one transcript line","another transcript line"]}. '
        "Each string must contain exactly one transcript line. Do not add timestamps, "
        "translations, explanations, markdown, speaker labels, or extra fields. If there is "
        'no spoken Japanese, return exactly {"lines":[]}.'
    ),
    **{code: _subtitle_lines(profile.name) for code, profile in LANGUAGES.items() if code != "ja"},
}
