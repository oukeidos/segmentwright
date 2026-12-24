"""Install and verify the public checkpoints used by speech segmentation.

Run `python -m segmentwright.speech_syntax.text_models` once. Normal inference
loads only local files. The folders mirror the model IDs so that UDMono can
also resolve its encoder locally.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

KANAME = "kanameaijp/punct-restore-multilingual-small"
ENCODER = "FacebookAI/xlm-roberta-large"
UDMONO = "TurkuNLP/udmono-models"
PACKS = {"ja": "ja_gsd", "en": "en_ewt"}

# Upstream Hub revisions and SHA-256 digests of the unmodified published files.
REVISIONS = {
    KANAME: "19c1e7bc6f57f7634ea172dc0d3f3dec4d5c3330",
    ENCODER: "c23d21b0620b635a76227c604d44e43a9f0ee389",
    UDMONO: "36ee6c0db24cf3d17c5db7598bc071477fa2d610",
}
FILES = {
    KANAME: {
        "LICENSE": "db4ecceaad89f88bcbb4356788d0bb1eba0743417f9c18ccde67fa0cad75e07e",
        "NOTICE": "9f3e43ce0197afbcf89864f6938e78ad61d7bd2b20a98f21914426ad3d694d27",
        "config.json": "6397aa6c99862d4bc3525898a39ac337127e903b2948b685c997f16bc9b085a4",
        "model.safetensors": "6b3d7808a99bc90523c09e7d71a2b76f4b700f34ad9708a4916f00b5b7ae1e8d",
        "tokenizer.json": "4379fe7f4a7af10b1ac15ffc8ae90f446f92082393699e9dd54b8c3b5ec0abad",
        "tokenizer_config.json": "14b147f2a4f939d9b12ab36e9633917040dd948fa78ce283b03402e4cf2c9cba",
    },
    ENCODER: {
        "README.md": "91cd3a7fe31e0695240283d76aad420bbbca29fe5fcc45f7c260362c2949beb9",
        "config.json": "ec7c3a99c58a38ebb702a2297f1c4586944e841b5eb29d201ff87e0f9c9abe0e",
        "model.safetensors": "2dfa19f172412917cab174da04b46e2134811b723666965fd0aabd97caa6e23b",
        "sentencepiece.bpe.model": (
            "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"
        ),
        "tokenizer.json": "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c",
        "tokenizer_config.json": "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce",
    },
    UDMONO: {
        "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        "README.md": "f2c9f645beb1671fdc1a1676ac2291bc3719426e64cf0659ee20d94abb0e16c5",
        "en_ewt/lemma_lexicon.json": (
            "1215b946363709e9e6a760d4fdb2d2c3dbdb373c6936dfbc03c144d445dea0c3"
        ),
        "en_ewt/meta.json": "6f97e367f35acd57ad0440eec1dba63a5a6f3e00e5379838936ec4bb83addea6",
        "en_ewt/parser.safetensors": (
            "de7c09f4e4c6520bd5fe036891e900bd8f62aaeae0cb966661e12e21fb1888c0"
        ),
        "en_ewt/parser_config.json": (
            "fb873e1711027c7074539fb140060ca527feb70e0e360ea099253649324684f0"
        ),
        "en_ewt/seg.safetensors": (
            "bc9650ded22067b5fadf205868f484018ffa634dac2e9d980471a8a7a065cb95"
        ),
        "en_ewt/seg_config.json": (
            "50bacb4a660aecd91675f864909695091376fab5e7bb035a8d319e6eae69d889"
        ),
        "en_ewt/vocabs.json": "e3ea56dc113ffc7ae21c783cad72f27c05f64fc593640a711acf83e317d25b0a",
        "ja_gsd/meta.json": "8241ed8c6139deed609cd96fe3754684b6dabcc91f0266824a6995ff7a2efba6",
        "ja_gsd/parser.safetensors": (
            "301a4421fcba752869662e2ed47d5bade14838bb0b6457d1bcf0122c1a0adeb9"
        ),
        "ja_gsd/parser_config.json": (
            "fb873e1711027c7074539fb140060ca527feb70e0e360ea099253649324684f0"
        ),
        "ja_gsd/seg.safetensors": (
            "56c9d7ea9ae10e53f792cf10443726b17f68bc211ef722b1b34cf4273391340a"
        ),
        "ja_gsd/seg_config.json": (
            "50bacb4a660aecd91675f864909695091376fab5e7bb035a8d319e6eae69d889"
        ),
        "ja_gsd/vocabs.json": "a4e7c73af63c6762648cdda3cf729eda46e6a26fd0bf6811cae8e9f8317009c7",
    },
}


def model_root() -> Path:
    path = os.getenv(
        "SEGMENTWRIGHT_SPEECH_TEXT_MODELS", "~/.cache/segmentwright/models/speech-text"
    )
    return Path(path).expanduser().resolve()


def _verify(path: Path, expected: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing speech text model file {path}. "
            "Run python -m segmentwright.speech_syntax.text_models"
        )
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Speech text model checksum mismatch for {path}")


def verify(root: Path, model: str, *, pack: str | None = None) -> None:
    """Verify only the language pack the current request will load."""
    for name, digest in FILES[model].items():
        if pack and "/" in name and name.split("/")[0] != pack:
            continue
        _verify(root / model / name, digest)
    if model == UDMONO:
        # A local encoder subfolder overrides the encoder specified in a pack.
        if (root / model / "encoder").exists():
            raise ValueError(f"Unexpected UDMono encoder override in {root / model}")
        verify(root, ENCODER)


def install(root: Path) -> None:
    """Fetch missing files only. Never replace an existing, mismatched file."""
    from huggingface_hub import hf_hub_download

    for model, files in FILES.items():
        for name, digest in files.items():
            path = root / model / name
            if not path.exists() and not path.is_symlink():
                hf_hub_download(
                    repo_id=model, filename=name, revision=REVISIONS[model], local_dir=root / model
                )
            _verify(path, digest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check installed files offline")
    args = parser.parse_args()
    root = model_root()
    if not args.verify:
        install(root)
    verify(root, KANAME)
    verify(root, UDMONO)
    print(f"Verified speech text models in {root}")


if __name__ == "__main__":
    main()
