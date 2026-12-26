"""Persistent model process to isolate the aligner's ML runtime from NeMo."""

import json
import os
import subprocess
import sys
from pathlib import Path

from .. import model_source, models
from ..alignment_models import nemotron_path
from ..config import COHERE_MODEL
from ..setup_runtime import runtime_path
from .base import AlignmentResult, LineSpan, TokenSpan
from .lines import UnalignedLinesError


class TimestampBackend:
    def __init__(self, device, model_name, language):
        self.name = "cohere" if model_name == COHERE_MODEL else "nemotron"
        self.device = device
        self.model = model_name
        self.language = language
        self.proc = None
        self.configure(True, [])

    def configure(self, repair, speech):
        self.repair = repair
        self.speech = speech

    def _runtime(self, *, load=False):
        runtime = Path(sys.prefix) / "alignment-runtimes" / self.name
        worker_python = runtime_path(self.name)
        override = os.getenv(f"SEGMENTWRIGHT_{self.name.upper()}_PYTHON")
        python = str(worker_python) if override or worker_python.is_file() else sys.executable
        env = os.environ.copy()
        variable = f"SEGMENTWRIGHT_{self.name.upper()}_MODEL"
        if runtime.is_dir():
            if worker_python != runtime / "venv/bin/python":
                env["PYTHONPATH"] = os.pathsep.join(
                    str(p) for p in (runtime / "lib", env.get("PYTHONPATH")) if p
                )
            if (runtime / "model").is_dir():
                env.setdefault(variable, str(runtime / "model"))
        use_ms = model_source.model_source() == "modelscope"
        if variable not in env:
            if self.name == "cohere":
                shared = models.shared_cohere()
                if shared is None and use_ms and load:
                    shared = models.install_cohere()
            else:
                shared = nemotron_path(download=load)
            if shared:
                env[variable] = str(shared)
        if use_ms:
            # Resolve the model here. A separate worker has no source context.
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            if load or variable in env:
                path = env.get(variable)
                if not path or not Path(path).expanduser().is_dir():
                    raise RuntimeError(f"ModelScope requires a local directory for {variable}")
                env[variable] = str(Path(path).expanduser().absolute())
        return python, env

    def check_runtime(self):
        python, env = self._runtime()
        modules = ["torch", "soundfile", "regex"]
        if self.name == "cohere":
            modules.append("transformers.models.cohere_asr_v2")
        else:
            modules.append("nemotron_fa_ultra")
        if self.language == "ja" and (self.repair or self.name == "nemotron"):
            modules.append("fugashi")
        check = (
            "import importlib.util as u, sys; "
            "sys.exit(any(u.find_spec(m) is None for m in sys.argv[1:]))"
        )
        try:
            subprocess.run(
                [python, "-c", check, *modules],
                env=env,
                check=True,
                timeout=60,
                capture_output=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(
                f"Missing {self.name} alignment runtime. See the worker setup in README."
            ) from exc

    def load(self):
        python, env = self._runtime(load=True)
        self.proc = subprocess.Popen(
            [
                python,
                "-u",
                str(Path(__file__).with_name("timestamp_worker.py")),
                self.name,
                self.model,
                self.device,
            ],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        if self.proc.stdout.readline().strip() != "ready":
            self.close()
            raise RuntimeError(
                f"Could not load {self.name}. See alignment.log and the worker setup in README."
            )

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
            self.proc.stdout.close()
            self.proc = None

    def align(self, path, lines, offset):
        request = dict(
            path=str(path),
            lines=lines,
            offset=offset,
            language=self.language,
            repair=self.repair,
            speech=[[s.start_sec - offset, s.end_sec - offset] for s in self.speech],
        )
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        reply = self.proc.stdout.readline()
        if not reply:
            raise RuntimeError("Alignment worker exited without a response")
        records = json.loads(reply)
        if isinstance(records, dict):
            raise UnalignedLinesError(records["error"], records.get("indices", []))
        spans = [
            LineSpan(r["line"], *r["new"], [TokenSpan(**t) for t in r["token_spans"]])
            for r in records
        ]
        return AlignmentResult(
            spans,
            dict(
                schema="segmentwright.timestamp_alignment.v1",
                model=self.model,
                language=self.language,
                offset_sec=offset,
                repair=self.repair,
                records=records,
                failed=False,
            ),
        )
