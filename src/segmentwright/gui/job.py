"""Desktop job settings. Use the CLI parser, presets and validation for the actual job."""

import argparse
import math
import re
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path

from .. import cli
from ..config import DEFAULT_GEMINI_MODEL, DEFAULT_SEGMENTATION, validate_config
from ..logging_utils import format_count
from ..scribe import defaults
from ..scribe.presets import PRESETS, asr_languages
from ..subtitle_spec import SUBTITLE_STYLES

TRANSCRIPT = "--transcript"
LOCAL = tuple(sorted(key for key, preset in PRESETS.items() if preset.output_mode == "local"))
OPENROUTER = (*(key for key in PRESETS if key not in LOCAL), "openrouter")
MODELS = (*LOCAL, "gemini", *OPENROUTER)
OUTPUTS = (*SUBTITLE_STYLES, "json")
MAX_WARNINGS = 100
MODEL_NAMES = {
    "cohere": "Cohere Transcribe 2.0",
    "granite": "Granite",
    "kanaria": "Kanaria Q8",
    "haas-ja": "Haas JA",
    "gemini": "Gemini",
    "openrouter": "Custom model",
    "astra": "Astra",
    "qwen-audio-3.1-asr-flash": "Qwen Audio 3.1 ASR Flash",
    "qwen-3.8-omni-flash": "Qwen 3.8 Omni Flash",
    "mai-transcribe-2.5": "MAI Transcribe 2.5",
    "scribe-v2": "Scribe v2",
    TRANSCRIPT: "Existing transcript",
}
MODEL_DEFAULTS = {
    "--openrouter-model": defaults.DEFAULT_MODEL,
    "--gemini-model": DEFAULT_GEMINI_MODEL,
}

PARSER = cli.build_parser()
FLAGS = {
    action.option_strings[0]: action
    for action in PARSER._actions
    if action.option_strings and action.dest not in ("help", "list_asr", "version")
}


def available(model: str, language: str, device: str) -> bool:
    if model == TRANSCRIPT:
        return True
    if model not in MODELS or language not in asr_languages(model):
        return False
    if device == "cpu" and model in ("granite", "haas-ja"):
        return False
    return not (model == "kanaria" and device == "cuda")


def destination(source: Path, suffix: str) -> Path:
    """Suggest a new sibling without following an existing output symlink."""
    path = source.with_suffix(suffix)
    for number in count(2):
        if not path.exists() and not path.is_symlink():
            return path
        path = source.with_name(f"{source.stem} ({number}){suffix}")


@dataclass
class Choices:
    language: str
    model: str = "cohere"
    device: str = "auto"
    style: str = "standard"
    markers: bool = True
    options: dict[str, str | bool] = field(default_factory=dict)

    @property
    def suffix(self) -> str:
        return ".json" if self.style == "json" else ".srt"

    @property
    def engine(self) -> str:
        if self.style == "json":
            return ""
        return self.options.get("--segmentation") or DEFAULT_SEGMENTATION

    @property
    def provider(self) -> str:
        if self.model in OPENROUTER:
            return "OpenRouter"
        if self.model == "gemini":
            return "Google"
        return "Local"

    @property
    def model_id(self) -> str:
        if self.model in ("gemini", "openrouter"):
            flag = f"--{self.model}-model"
            return self.options.get(flag, MODEL_DEFAULTS[flag]).strip()
        return PRESETS[self.model].model if self.model in PRESETS else ""

    @property
    def model_name(self) -> str:
        if self.model == "openrouter":
            return self.model_id
        if self.model == "gemini" and self.model_id != DEFAULT_GEMINI_MODEL:
            return self.model_id
        return MODEL_NAMES.get(self.model, self.model)

    def fields(self) -> dict[str, str | bool]:
        return {
            **MODEL_DEFAULTS,
            **self.options,
            "--asr": self.model,
            "--language": self.language,
            "--device": self.device,
            "--transcribe-only": self.style == "json",
            "--segmentation": self.options.get("--segmentation") or DEFAULT_SEGMENTATION,
            "--subtitle-style": "standard" if self.style == "json" else self.style,
            "--speaker-markers": self.markers,
        }

    @classmethod
    def from_fields(cls, values):
        values = values.copy()
        style = values.pop("--subtitle-style")
        return cls(
            language=values.pop("--language"),
            model=values.pop("--asr"),
            device=values.pop("--device"),
            style="json" if values.pop("--transcribe-only") else style,
            markers=values.pop("--speaker-markers"),
            options={
                flag: v
                for flag, v in values.items()
                if (flag in MODEL_DEFAULTS or v != "") and v != FLAGS[flag].default
            },
        )

    def pages(self) -> dict[str, dict[str, list[str]]]:
        """Group settings by task. Only these fields reach the job, even after a source change."""
        source = ["--asr"]
        if self.model in ("openrouter", "gemini"):
            source.append(f"--{self.model}-model")
        if self.model == TRANSCRIPT:
            source.append("--transcript")
        source.append("--language")
        transcription = {"": source}
        if self.provider != "Local":
            transcription["API access"] = ["--env-file"]
        pages = {"Transcription": transcription}
        if self.model == "gemini":
            pages["Gemini"] = {
                "Instructions": ["--prompt-preset", "--prompt-text"],
                "Generation": ["--gemini-thinking-level", "--gemini-temperature"],
            }

        output = [] if self.model == TRANSCRIPT else ["--transcribe-only"]
        if self.engine:
            output.append("--segmentation")
        pages["Output"] = {"": output}
        if self.engine == "speech-syntax":
            pages["Output"]["Subtitle layout"] = [
                "--subtitle-style",
                "--speaker-markers",
                "--max-chars-per-line",
                "--max-lines",
            ]
            pages["Output"]["Timing"] = [
                "--min-cue-duration",
                "--max-cue-duration",
                "--max-cps",
                "--strict-cps",
            ]
        elif self.engine:
            pages["Output"]["Alignment"] = ["--alignment-model", "--repair"]
            if self.engine == "llm":
                pages["Output"]["Ollama"] = [
                    "--resegmentation-model",
                    "--resegmentation-prompt",
                    "--no-resegmentation-preserve-line-breaks",
                ]

        hardware = ["--device"]
        if self.model == "cohere":
            hardware.append("--cohere-batch-size")
        elif self.model == "haas-ja":
            hardware.extend(["--haas-batch-size", "--no-haas-speaker-split"])
        if self.engine == "speech-syntax":
            hardware.append("--speech-batch-size")
        pages["Processing"] = {"Local processing": hardware}
        if self.model != TRANSCRIPT:
            pages["Processing"]["Audio chunks"] = ["--target-chunk-sec", "--max-chunk-sec"]
        return pages

    def arguments(self, media: Path, output: Path) -> list[str]:
        if not available(self.model, self.language, self.device):
            if self.model not in MODELS:
                raise ValueError("Unknown --asr preset.")
            if self.language not in asr_languages(self.model):
                codes = ", ".join(asr_languages(self.model))
                raise ValueError(f"Supported languages for {self.model} are {codes}.")
            device = "cpu" if self.model == "kanaria" else "cuda"
            raise ValueError(f"For {self.model}, set --device to auto or {device}.")
        if self.model == TRANSCRIPT and not self.options.get("--transcript"):
            raise ValueError("Choose a transcript JSON file.")
        if self.model == "openrouter" and not re.fullmatch(r"[\w.-]+/[\w.:-]+", self.model_id):
            raise ValueError("Enter an OpenRouter model ID in the form provider/model.")
        if self.model == "gemini" and not self.model_id:
            raise ValueError("Enter a Gemini model ID.")
        args = []
        values = self.fields()
        for page in self.pages().values():
            for flag in (flag for group in page.values() for flag in group):
                action = FLAGS[flag]
                value = values.get(flag)
                if flag == "--asr" and self.model == TRANSCRIPT:
                    continue
                if value is None or value == "":
                    continue
                if isinstance(action, argparse.BooleanOptionalAction):
                    if not value:
                        args.append(action.option_strings[1])
                elif action.nargs == 0:
                    if value:
                        args.append(flag)
                else:
                    if action.type in (float, int):
                        try:
                            if not math.isfinite(action.type(value)):
                                raise ValueError
                        except (ValueError, OverflowError) as exc:
                            raise ValueError(f"Invalid number for {flag}.") from exc
                    if action.choices and value not in action.choices:
                        raise ValueError(f"Invalid value for {flag}.")
                    # Treat even a custom prompt starting with '-' as one literal value.
                    if flag == "--prompt-preset" and self.options.get("--prompt-text"):
                        continue
                    if value.startswith("-"):
                        args.append(f"{flag}={value}")
                    else:
                        args.extend([flag, value])
        return [*args, str(media.absolute()), str(output.absolute())]

    def validated_arguments(self, media: Path, output: Path) -> list[str]:
        args = self.arguments(media, output)
        config = cli.build_config(PARSER.parse_args(args))
        validate_config(config)
        return args


@dataclass
class Progress:
    """Keep stage progress and bounded job diagnostics without retaining the CLI log."""

    stage: str = ""
    done: int = 0
    total: int = 0
    failure: str = ""
    cue_count: int | None = None
    warnings: list[str] = field(default_factory=list)
    warning_count: int = 0

    @property
    def result(self) -> str:
        if self.cue_count is None:
            return "Saved"
        count = format_count(self.cue_count, "cue")
        return f"Saved · {count}" if self.cue_count else "0 cues · Check input"

    def read(self, line: str) -> None:
        if line.startswith(("Failed: ", "segmentwright: ")):
            self.failure = line.partition(": ")[2][:512]
            return
        if result := re.match(r"^Success: wrote (\d+) cues? to ", line):
            self.cue_count = int(result[1])
            return
        # Transcript validation is emitted by both logging and ConsoleReporter.
        if line.startswith("WARNING Transcript validation warning"):
            return
        if line.startswith(
            ("Warning: ", "WARNING ", "Cohere warning: ", "Haas warning: ", "Kanaria warning: ")
        ):
            self.warning_count += 1
            warning = line.removeprefix("Warning: ").removeprefix("WARNING ")[:256]
            if len(self.warnings) < MAX_WARNINGS:
                self.warnings.append(warning)
            else:
                # Retain early upload warnings as well as the final timing check.
                self.warnings[-1] = warning
            return
        stage = re.match(r"^\[\d+\] (.+?)\.\.\.", line)
        phase = re.match(r"^  \d+/\d+ (.+?)\.\.\.", line)
        chunks = re.match(
            r"^  .+?: (?:chunk )?(\d+)/(\d+) (?:chunks? complete|transcribed|cache hit)", line
        ) or re.match(r"^  chunk (\d+)/(\d+)(?::|$)", line)
        if match := stage or phase:
            self.stage = match[1]
            self.done = self.total = 0
        elif chunks:
            done, total = int(chunks[1]), int(chunks[2])
            if 0 <= done <= total and total:
                self.done, self.total = done, total
