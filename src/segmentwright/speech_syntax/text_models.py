"""Install and verify the public checkpoints used by speech segmentation.

Install the shared models and the requested language packs. Normal inference
uses only local files. The layout mirrors the upstream repository IDs so
UDMono can resolve its shared encoder offline.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

from .. import model_source as hub
from ..languages import LANGUAGES

HORIZON = "Horizon-Labs/punctuation-restoration-small"
ENCODER = "FacebookAI/xlm-roberta-large"
UDMONO = "TurkuNLP/udmono-models"
PACKS = {code: language.pack for code, language in LANGUAGES.items()}
DEFAULT_LANGUAGES = ("ja", "en")

# Upstream Hub revisions and SHA-256 digests of the unmodified published files.
REVISIONS = {
    HORIZON: "23399c0377ed6202a3b8a79265087db6f92bafc8",
    ENCODER: "c23d21b0620b635a76227c604d44e43a9f0ee389",
    UDMONO: "36ee6c0db24cf3d17c5db7598bc071477fa2d610",
}
FILES = {
    HORIZON: {
        "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
        "NOTICE": "74b3592d7abe959e9f2c3693203a60e3844d482742aaffb599105ec063b30af3",
        "config.json": "f457c77954f0720ff2c0624b92714fb551bd19c42fba0625ee7af1740df49e05",
        "model.safetensors": "85f724b61415c131afa1eb308bafefa99799221b1fbade5e59568e55b3dc6e48",
        "tokenizer.json": "f34b44a6dc8a0eef651bfa10e8325057530152606a69d9c3b6ae02efb1558f0a",
        "tokenizer_config.json": "ea349495764b24570b4560fe2e4a557e5c0a47e6bce782c2409b1d6445cf8633",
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
    },
}
# UDMono language packs use identical adapter configurations on this revision.
_PARSER_CONFIG = "fb873e1711027c7074539fb140060ca527feb70e0e360ea099253649324684f0"
_SEG_CONFIG = "50bacb4a660aecd91675f864909695091376fab5e7bb035a8d319e6eae69d889"
_PACK_FILES = {
    "de_gsd": {
        "meta.json": "1d5d2f9f8d2f5b4c31c99dd10d8cac62c8793aff52a375d8c5e931c0b162e19d",
        "parser.safetensors": "4804a48de4159ce2d3433f8ef9d0b4690ae21a95ee4cebe085e080b895b59e5d",
        "seg.safetensors": "c1bbdfc04711faf6121d41a72d4ad72210599b3623e9296fdd0c755675293adb",
        "vocabs.json": "eb451cd8d5bdb4a7b18486d267e0f353a397165b6858e62b1955cca2d669972b",
    },
    "en_ewt": {
        "meta.json": "6f97e367f35acd57ad0440eec1dba63a5a6f3e00e5379838936ec4bb83addea6",
        "parser.safetensors": "de7c09f4e4c6520bd5fe036891e900bd8f62aaeae0cb966661e12e21fb1888c0",
        "seg.safetensors": "bc9650ded22067b5fadf205868f484018ffa634dac2e9d980471a8a7a065cb95",
        "vocabs.json": "e3ea56dc113ffc7ae21c783cad72f27c05f64fc593640a711acf83e317d25b0a",
    },
    "es_ancora": {
        "meta.json": "4fa283281ef2c30a6177209a4c7e374ee540a46c304bfc8e2e8363b6e8e20110",
        "parser.safetensors": "c1152791a370984ae6bbc0c780f02fdfbea20f68f16882825f07ad7ea4c47e24",
        "seg.safetensors": "27cfc585bc524e8ece419101ff1a5d82462a0cddd90909a105536a16558c79e5",
        "vocabs.json": "8d67859b451c69944a54fc010759b5da4062f6885e9ae60feda74d385a0f52a8",
    },
    "fr_gsd": {
        "meta.json": "46036d8daf37ffd06c8890ad2dbaa2c3f22782b3d1d68ab5bc0e04fd80a355cb",
        "parser.safetensors": "8ff1ae6223e2d432fb08dec63c0726a7f5771aaccdef19bf366173c7e7f18489",
        "seg.safetensors": "784a19f2e2cb4612ee2e270499b46cbd780f3932767cf2ed2b77b1c5a579e48e",
        "vocabs.json": "41d09976f952704174dc1f7889d3e3ef7d0974544bc39c19cb21be110773b761",
    },
    "it_parlamint": {
        "meta.json": "c776a5e185af1c0b613fde9718061edbcfc3d31de1d025c9ec5f4dd8b27c58d5",
        "parser.safetensors": "13930da63e83ce440b3105c307f891a162e708980b720c42da0f79dddca402d5",
        "seg.safetensors": "a8c2d25af0d3b03ac0104c2323c963d436806401adeeea32d03e9c1e23d5e775",
        "vocabs.json": "c07786bec277d122037a2acd74354f427c5c7f0816e597ff2edec2c9e10d259e",
    },
    "ja_gsd": {
        "meta.json": "8241ed8c6139deed609cd96fe3754684b6dabcc91f0266824a6995ff7a2efba6",
        "parser.safetensors": "301a4421fcba752869662e2ed47d5bade14838bb0b6457d1bcf0122c1a0adeb9",
        "seg.safetensors": "56c9d7ea9ae10e53f792cf10443726b17f68bc211ef722b1b34cf4273391340a",
        "vocabs.json": "a4e7c73af63c6762648cdda3cf729eda46e6a26fd0bf6811cae8e9f8317009c7",
    },
    "ko_kaist": {
        "meta.json": "0945e8f71bd320f3e613dcb5cff17bed0bc4376078ef71a0002481f85c987ba0",
        "parser.safetensors": "ea5ec20dde2d88a6174421d3dcc67336e4a91c16f3ca60a718fdd301345858a8",
        "seg.safetensors": "b2d25562da09b5f33888c12c54fff37979dc25e090fc106a6247288c4b9d86a6",
        "vocabs.json": "730514cf648fe113dfd5d26ea89e6ae7a909caac1f3cdbfc9e16b3ec763941d5",
    },
    "nl_alpino": {
        "meta.json": "83d31985c39e0144775af4d24f34146b0514ce98aa7bdea4fab0b700d03347ec",
        "parser.safetensors": "9142d4ded54faf74de3cc6a9ad41238ddad6e7b6fd11f7f99e8c290196a7df59",
        "seg.safetensors": "17607f2768c15f0f78b78fc1e2b041d59316c5d1a9778fe77a3b854dc5d2e699",
        "vocabs.json": "0c9ea1741aa2539335c0529d7d4f3bbf49594800c9ee7e8512d25f7264f1bde7",
    },
    "pt_bosque": {
        "meta.json": "961eb576be99e3a8c9e437e29f8b4af93be7a4daff655c36bfbfd33e233fabe1",
        "parser.safetensors": "edf7a37cc6a9ef277bb78d17787d448085e487909ce989f2b2704759f691a0bd",
        "seg.safetensors": "69ee2bfa77591687ae3ebbecb91cfe1aa860ba9556fca5bef70ae544430ed016",
        "vocabs.json": "9d643421d2fa93d63b11bf9747399da52bd1f59a4245f402dcaa9bed1a4de9ec",
    },
    "zh_gsdsimp": {
        "meta.json": "c06a59b439209f8d6233d338120bbad411fb681da3ac8e3861daeabc03edb2bb",
        "parser.safetensors": "08c94b2031a925f7e13435a948527100513c30bf826c47475dace7ca60b6173d",
        "seg.safetensors": "f68fcd01d344099ae5d0fa4354c5da47746b24a3a39fe7474bd8a5d87db60867",
        "vocabs.json": "a5a4da27359bf09ef1307978fcac0755c3538a8b595469c4f5f264008c48707e",
    },
}
for _pack, _files in _PACK_FILES.items():
    FILES[UDMONO][f"{_pack}/parser_config.json"] = _PARSER_CONFIG
    FILES[UDMONO][f"{_pack}/seg_config.json"] = _SEG_CONFIG
    FILES[UDMONO].update({f"{_pack}/{name}": digest for name, digest in _files.items()})

# Older installs can contain an optional training lemma dictionary. UDMono
# reads it if present, so authenticate it too, but never download it.
_OPTIONAL_LEXICONS = {
    "de_gsd": "7a4a783012c2fb7f2c11a342a68de12411089d7c75bef59fa333746c846d9c5c",
    "en_ewt": "1215b946363709e9e6a760d4fdb2d2c3dbdb373c6936dfbc03c144d445dea0c3",
    "it_parlamint": "c483f6eb1611054441953f0102694c4bd8e1a9026932bef76fea6962710b1de3",
    "nl_alpino": "c29a43e47a6d2a2d588dbea90dfda4d7a39baf3c5f2e464e0d0555ddb24a0796",
}


def model_root() -> Path:
    path = os.getenv(
        "SEGMENTWRIGHT_SPEECH_TEXT_MODELS", "~/.cache/segmentwright/models/speech-text"
    )
    return Path(path).expanduser().resolve()


def _verify(path: Path, expected: str) -> None:
    if not path.is_file():
        code = next((code for code, pack in PACKS.items() if pack == path.parent.name), None)
        selection = f"--language {code}" if code else "--all"
        raise FileNotFoundError(
            f"Missing speech text model file {path}. "
            f"Run segmentwright setup {selection} (add --device cpu for CPU)."
        )
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Speech text model checksum mismatch for {path}")


def _ensure(root: Path, model: str, packs: set[str], *, download: bool) -> None:
    if model == UDMONO:
        # A local encoder subfolder overrides the encoder specified in a pack.
        if (root / model / "encoder").exists():
            raise ValueError(f"Unexpected UDMono encoder override in {root / model}")
        for pack in sorted(packs):
            if f"{pack}/meta.json" not in FILES[model]:
                raise ValueError(f"Unknown UDMono pack {pack!r}")
            lexicon = root / model / pack / "lemma_lexicon.json"
            if lexicon.exists() or lexicon.is_symlink():
                if pack not in _OPTIONAL_LEXICONS:
                    raise ValueError(f"Unexpected UDMono lexicon {lexicon}")
                _verify(lexicon, _OPTIONAL_LEXICONS[pack])
    for name, digest in FILES[model].items():
        if model == UDMONO and "/" in name and name.partition("/")[0] not in packs:
            continue
        path = root / model / name
        if download and not path.exists() and not path.is_symlink():
            if name.endswith(".safetensors"):
                print(f"  Downloading {model}/{name} ...", file=sys.stderr, flush=True)
            if hub.model_source() == "modelscope":
                # fetch_ms verifies the pinned digest before publishing the file.
                hub.fetch_ms(model, REVISIONS[model], name, path, digest)
                continue
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                repo_id=model, filename=name, revision=REVISIONS[model], local_dir=root / model
            )
        _verify(path, digest)


def verify(root: Path, model: str, *, pack: str | None = None) -> None:
    """Verify the current worker's checkpoint and its dependencies offline."""
    _ensure(root, model, set(PACKS.values()) if pack is None else {pack}, download=False)
    if model == UDMONO:
        verify(root, ENCODER)


def install(
    root: Path, *, languages: tuple[str, ...] = DEFAULT_LANGUAGES, verify_only: bool = False
) -> None:
    """Fetch missing files only. Never replace an existing, mismatched file."""
    if not languages or set(languages) - PACKS.keys():
        raise ValueError(f"Expected supported speech text languages, got {languages!r}")
    packs = {PACKS[code] for code in languages}
    for model in FILES:
        _ensure(root, model, packs, download=not verify_only)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--language",
        choices=tuple(PACKS),
        action="append",
        help="Install or verify this language. Repeat to select several (default: ja and en).",
    )
    group.add_argument("--all", action="store_true", help="Select every supported language")
    parser.add_argument("--verify", action="store_true", help="Check installed files offline")
    hub.add_model_source(parser)
    args = parser.parse_args()
    root = model_root()
    languages = tuple(PACKS if args.all else dict.fromkeys(args.language or DEFAULT_LANGUAGES))
    if args.verify:
        if args.model_source is not None:
            parser.error("--model-source cannot be combined with --verify")
        install(root, languages=languages, verify_only=True)
    else:
        with hub.using_model_source(args.model_source):
            install(root, languages=languages)
    print(f"Verified speech text models for {', '.join(languages)} in {root}")


if __name__ == "__main__":
    main()
