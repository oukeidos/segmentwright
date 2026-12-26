"""Install or inspect the same component selection. Bootstrap has only the stdlib."""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .engines import DEFAULT_SEGMENTATION, SEGMENTATION_MODES
from .languages import CODES
from .media import require_ffmpeg
from .model_source import add_model_source, using_model_source
from .scribe.local_management import LOCAL_PRESETS, validate_asr_source
from .scribe.presets import asr_languages


@dataclass(frozen=True)
class Plan:
    editor: str | None
    device: str
    languages: tuple[str, ...]
    asr: tuple[str, ...]
    alignment: str | None
    vad: Path | None
    github: bool
    source: Path | None
    model_source: str | None = None

    @property
    def runtimes(self) -> tuple[str, ...]:
        if self.editor == "speech-syntax":
            return ("audio", "moss", "udmono")
        if self.editor == "ja-classic":
            return ("audio", "moss", "ginza")
        if self.alignment in ("cohere", "nemotron"):
            return (self.alignment,)
        return ()


def parse(action: str, argv: list[str]) -> tuple[Plan, bool]:
    fresh = action == "install"
    doctor = action == "doctor"
    parser = argparse.ArgumentParser(
        prog="./install" if fresh else f"segmentwright {action}",
        description=(
            "Check installed components offline. No downloads or repairs."
            if doctor
            else "Install and check the default editor or selected components."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Runtime to prepare or check (default: cuda).",
    )
    parser.add_argument(
        "--segmentation",
        choices=SEGMENTATION_MODES,
        help="Editor to prepare or check (default: speech-syntax).",
    )
    parser.add_argument(
        "--asr",
        choices=LOCAL_PRESETS,
        help=(
            "Also prepare this transcription preset."
            if fresh
            else "Select just this local preset unless --segmentation is also given."
        ),
    )
    languages = parser.add_mutually_exclusive_group()
    languages.add_argument(
        "--language",
        choices=CODES,
        action="append",
        help="Repeat to select several. Defaults to "
        + ("installed packs." if doctor else "all ten for speech-syntax."),
    )
    languages.add_argument("--all", action="store_true", help="Select all ten syntax packs.")
    parser.add_argument(
        "--alignment-model",
        choices=("cohere", "nemotron", "parakeet"),
        help="Standalone backend for keep-lines or llm.",
    )
    parser.add_argument("--firered-vad-model-dir", type=Path, metavar="DIR")
    if not doctor:
        add_model_source(parser)
        source = parser.add_mutually_exclusive_group()
        source.add_argument(
            "--github", action="store_true", help="Fetch private ja-classic bundle."
        )
        source.add_argument("--source", type=Path, metavar="DIR", help="Local ja-classic bundle.")
        parser.add_argument("--dry-run", action="store_true", help="Preview without installing.")
    args = parser.parse_args(argv)
    editor = args.segmentation
    if editor is None and (fresh or not args.asr):
        editor = DEFAULT_SEGMENTATION
    if (getattr(args, "github", False) or getattr(args, "source", None)) and editor != "ja-classic":
        parser.error("--source and --github require --segmentation ja-classic")
    if args.device == "cpu" and (editor == "ja-classic" or args.asr in ("granite", "haas-ja")):
        parser.error("The selected component requires CUDA.")
    if args.all and editor != "speech-syntax":
        parser.error("--all selects speech-syntax packs only")
    if not editor and args.firered_vad_model_dir:
        parser.error("--firered-vad-model-dir applies to the editor, not an ASR preset")
    alignment = None
    if editor in ("llm", "keep-lines"):
        alignment = args.alignment_model or "cohere"
    elif args.alignment_model:
        parser.error("--alignment-model requires --segmentation llm or keep-lines")
    if args.language and args.asr and set(args.language) - set(asr_languages(args.asr)):
        parser.error(f"{args.asr} supports: {' '.join(asr_languages(args.asr))}")
    selected = tuple(dict.fromkeys(args.language or ()))
    if editor == "ja-classic":
        if selected and selected != ("ja",):
            parser.error("ja-classic requires Japanese")
        selected = ("ja",)
    if alignment == "parakeet" and set(selected) - {"ja", "en"}:
        parser.error("Parakeet alignment supports ja and en only")
    if editor == "speech-syntax" and not selected:
        if doctor and not args.all:
            from .models.catalog import installed_languages

            selected = installed_languages()
        selected = selected or CODES
    required = {"speech-syntax": "cohere", "ja-classic": "kanaria"}.get(editor)
    presets = tuple(dict.fromkeys(p for p in (required, args.asr) if p))
    selected_source = None
    if not doctor:
        try:
            with using_model_source(args.model_source) as selected_source:
                for preset in presets:
                    validate_asr_source(preset)
        except ValueError as exc:
            parser.error(str(exc))
    plan = Plan(
        editor,
        args.device,
        selected,
        presets,
        alignment,
        args.firered_vad_model_dir,
        getattr(args, "github", False),
        getattr(args, "source", None),
        selected_source,
    )
    return plan, getattr(args, "dry_run", False)


def _system() -> None:
    from .scribe.local.runtime import supported

    supported()
    require_ffmpeg()


def _base(root: Path, device: str) -> None:
    """Keep the locked CUDA solution separate from the CPU-only package set."""
    _system()
    env = root / ".venv"
    python = env / "bin/python"
    if env.exists():
        if not python.is_file():
            raise RuntimeError(f"{env} is not a valid virtual environment. Use a fresh checkout.")
        # Do not let uv silently recreate an environment containing legacy workers.
        check = subprocess.run(
            [str(python), "-I", "-c", "import sys; print(sys.version_info[:2] == (3, 12))"],
            capture_output=True,
            text=True,
        )
        if check.returncode or check.stdout.strip() != "True":
            raise RuntimeError("Existing .venv needs Python 3.12. Use a fresh checkout.")

    def uv(*args: str) -> None:
        subprocess.run(["uv", *args], cwd=root, check=True)

    print(f"Installing the main Python environment ({device}) in {env}", flush=True)
    if device == "cuda":
        uv("sync", "--locked", "--extra", "speech", "--inexact", "--python", "3.12")
    else:
        if not python.exists():
            uv("venv", "--python", "3.12", ".venv")
        uv(
            "pip",
            "install",
            "--python",
            str(python),
            "--torch-backend",
            "cpu",
            "--require-hashes",
            "-r",
            "requirements-cpu.lock",
        )
        uv("pip", "install", "--python", str(python), "--no-deps", "-e", ".[speech]")


def bootstrap(root: Path, argv: list[str]) -> int:
    plan, dry = parse("install", argv)
    with using_model_source(plan.model_source):
        return _bootstrap(root, argv, plan, dry)


def _bootstrap(root: Path, argv: list[str], plan: Plan, dry: bool) -> int:
    try:
        if dry:
            _describe(plan)
            return 0
        if plan.editor == "speech-syntax":
            from .models.catalog import check_space

            check_space(plan.languages, plan.vad)
        _base(root, plan.device)
        cli = root / ".venv/bin/segmentwright"
        if not any(a.split("=")[0] == "--segmentation" for a in argv):
            argv = [*argv, "--segmentation", DEFAULT_SEGMENTATION]
        result = subprocess.run([str(cli), "setup", *argv])
        if result.returncode:
            return result.returncode
        print("In a new shell run: source " + shlex.quote(str(root / ".venv/bin/activate")))
        return 0
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Installation failed: {exc}", file=sys.stderr)
        return 1


def _describe(plan: Plan) -> None:
    print("Device:", plan.device if plan.editor or plan.asr != ("kanaria",) else "cpu")
    if plan.model_source:
        print("Model source:", plan.model_source)
    if plan.editor:
        print("Editor:", plan.editor)
    if plan.languages:
        print("Languages:", ", ".join(plan.languages))
    if plan.asr:
        print("Local transcription workers:", ", ".join(plan.asr))
    if plan.runtimes:
        print("Isolated runtimes:", ", ".join(plan.runtimes))
    if plan.editor == "speech-syntax":
        from .models.catalog import missing_bytes

        missing = missing_bytes(plan.languages, plan.vad)
        print(
            f"Public model files needed: ~{missing / 1e9:.2f} GB "
            "(excluding Python dependencies and optional presets)"
        )
    if plan.editor == "ja-classic":
        print("Private ja-integrated bundle required.")
    if plan.alignment:
        print("Standalone alignment:", plan.alignment)
        if plan.model_source == "huggingface":
            print("Alignment weights may download on first use.")
    if plan.editor == "llm":
        print("Ollama is managed separately. Install it and pull your model before using llm.")
    print(
        f"Space available at home: {shutil.disk_usage(Path.home()).free / 1e9:.2f} GB", flush=True
    )


def _check_system(plan: Plan) -> None:
    _system()
    if not plan.editor:
        return
    from .preflight import REQUIRED_RUNTIME_MODULES, module_available

    missing = [name for name in REQUIRED_RUNTIME_MODULES if not module_available(name)]
    if missing:
        raise RuntimeError(
            f"Missing application dependencies: {', '.join(missing)}. Run ./install."
        )
    if plan.editor in ("speech-syntax", "ja-classic"):
        from .speech_syntax.runtime import check_layout_runtime

        check_layout_runtime()
    if plan.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the NVIDIA driver or use --device cpu.")
        if plan.editor in ("speech-syntax", "ja-classic") and not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError(
                "This editor requires native GPU bfloat16 or speech-syntax --device cpu."
            )


def _worker(name: str, device: str, install: bool) -> None:
    from importlib import import_module

    from .scribe import cohere, haas, kanaria, local

    package = {"cohere": cohere, "haas-ja": haas, "kanaria": kanaria, "granite": local}[name]
    runtime = import_module(".runtime", package.__name__)
    options = {}
    root = runtime.home() if name == "granite" else runtime.root()
    active = root / "active.json"
    if name == "cohere":
        options["device"] = device
        if runtime.installation_device(device) == "cpu":
            active = root / "active-cpu.json"
    # An existing invalid installation needs explicit intervention. Do not
    # silently replace it or retry a failed hardware probe by reinstalling.
    if install and not active.exists() and not active.is_symlink():
        runtime.install(**options)
    else:
        runtime.doctor(**options)


def _classic(plan: Plan, install: bool) -> None:
    from . import models

    if install and (plan.source or plan.github):
        src = ["--source", str(plan.source)] if plan.source else ["--github"]
        if models.cli(["install", models.MODEL, *src]):
            raise RuntimeError("Could not install the private Japanese bundle.")
    else:
        models.require_model()


def _libraries(name: str, plan: Plan, install: bool) -> None:
    from . import setup_runtime

    if install:
        setup_runtime.install_runtime(name, device=plan.device)
    elif not setup_runtime.runtime_ready(name, device=plan.device):
        target = setup_runtime.runtime_path(name, device=plan.device)
        raise RuntimeError(f"Missing or incompatible {name} runtime at {target}")


def _text(plan: Plan, install: bool) -> None:
    from .speech_syntax import text, text_models

    text_models.install(text_models.model_root(), languages=plan.languages, verify_only=not install)
    # All packs above are individually verified. Probe each shared worker once.
    text.preflight(plan.languages[0], device=plan.device)


def _standalone(plan: Plan, install: bool) -> None:
    from .config import DEFAULT_FIRE_RED_VAD_MODEL_DIR
    from .model_download import ensure_vad_directory

    ensure_vad_directory(plan.vad or DEFAULT_FIRE_RED_VAD_MODEL_DIR, auto_download=install)
    if install and plan.model_source == "modelscope":
        if plan.alignment == "cohere":
            from .models import install_cohere

            install_cohere()
        elif plan.alignment:
            from .alignment_models import prepare

            prepare(plan.alignment, plan.languages)
    if plan.alignment != "parakeet":
        from .aligners.timestamp import TimestampBackend
        from .config import COHERE_MODEL, NEMOTRON_MODEL

        model = COHERE_MODEL if plan.alignment == "cohere" else NEMOTRON_MODEL
        TimestampBackend(plan.device, model, "ja").check_runtime()


def _steps(plan: Plan, install: bool) -> list[tuple[str, Callable[[], object]]]:
    from . import models
    from .speech_syntax import audio

    steps: list[tuple[str, Callable[[], object]]] = [
        ("System and application", lambda: _check_system(plan))
    ]
    if plan.editor == "ja-classic":
        steps.append(("Private Japanese model", lambda: _classic(plan, install)))
    for name in plan.runtimes:
        steps.append((f"Runtime: {name}", lambda name=name: _libraries(name, plan, install)))
    for name in plan.asr:
        steps.append((f"Local ASR: {name}", lambda name=name: _worker(name, plan.device, install)))
    if plan.editor in ("speech-syntax", "ja-classic"):
        if install:
            steps.append(("Shared audio models", lambda: models.install_external(plan.vad)))
        steps.append(("Verify audio models", lambda: audio.runtime_paths(plan.vad)))
    if plan.editor == "speech-syntax":
        steps.append(("Syntax packs and text workers", lambda: _text(plan, install)))
    if plan.alignment:
        steps.append(("VAD and standalone alignment", lambda: _standalone(plan, install)))
    return steps


def manage(action: str, argv: list[str]) -> int:
    plan, dry = parse(action, argv)
    with using_model_source(plan.model_source or "huggingface"):
        return _manage(plan, dry, action == "setup", argv)


def _manage(plan: Plan, dry: bool, install: bool, argv: list[str]) -> int:
    label = "Setup plan"
    try:
        _describe(plan)
        if dry:
            return 0
        if install and not shutil.which("uv"):
            raise RuntimeError("Install uv before setting up local runtimes.")
        if install and plan.editor == "speech-syntax":
            from .models.catalog import check_space

            label = "Model storage"
            check_space(plan.languages, plan.vad)
        steps = _steps(plan, install)
        for index, (label, run) in enumerate(steps, 1):
            print(f"[{index}/{len(steps)}] {label} ...", flush=True)
            run()
            print(f"  OK: {label}", flush=True)
    except KeyboardInterrupt:
        print(f"Interrupted during {label}", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"{label} failed: {exc}", file=sys.stderr)
        print(
            "After resolving the error, run: " + shlex.join(["segmentwright", "setup", *argv]),
            file=sys.stderr,
        )
        return 1
    print(
        "Selected components verified."
        + (" Use --device cpu for CPU jobs." if plan.device == "cpu" else "")
    )
    return 0
