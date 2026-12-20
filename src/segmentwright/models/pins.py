"""Frozen Japanese inference v1. File sizes in bytes and SHA-256 digests.

These values ship in the product wheel. Never load pins from a user-supplied
bundle, particularly for sklearn estimators serialized using joblib.
"""

VERSION = "1.0.2"
MODEL = "ja-integrated"
# https://huggingface.co/CohereLabs/cohere-transcribe-2.0/commit/e7a14c47621a0b2f905fe22e42f601ac0e218201
SOURCES = {
    "cohere": ("CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201"),
    "nemotron": ("nvidia/Nemotron-3-Diarization", "52a432672732425e4c19765b9fec9b5810e6f4ba"),
    "vad": ("FireRedTeam/FireRedVAD", "7990aaccc6b7aec1e527743bd30201f2c4a03b8c"),
}
FILES = {
    "ja-integrated": {
        "C5.safetensors": (
            529378188,
            "f4a2e10cfe70799f0c851206c45610d958a7ce08ee5328422864e119b571a044",
        ),
        "clock.joblib": (
            652155,
            "d85004e03fa71dbaf7fa099c3f237d8cbfe1675cf2793a5af85700aec07279c1",
        ),
        "compact-lock.json": (
            567,
            "554fb99b4f334f7151d3a5ca11880a279cf2689e0cd6d933dda9fcfe2797ebf3",
        ),
        "config.json": (1225, "4addf9d5c4abafb6df22cbd15aae58d530b27b5e5a78903d996def5d7c30e6a2"),
        "decoder-settings.json": (
            118,
            "75054ec83967a15d23443a3d796e1b467fbfa67a0875bd04d6024380f2668a9e",
        ),
        "direct.safetensors": (
            529378188,
            "a802e44f7dd5a220cc4450cf257abb51943742767e8de7d5892d0324c26d3407",
        ),
        "lang.safetensors": (
            529378960,
            "d7600e0d04b29819776f39829c72ee2c3324aabeff2360aa686a06f8117ed06d",
        ),
        "norm.npz": (1240, "bbc8dc3cf2f21fefc7308f5a05c5ea4fca914b5052336dcdfb970d80f31bd4d4"),
        "point-vocabulary.json": (
            13047,
            "7432b14ca6ab200a51302f74d702dacd5f4d02be6ccc83efd3c7237809246e1a",
        ),
        "point.joblib": (
            693202,
            "2b00226ba21de199621c8b1f8abfbfba59530be57a2341c46e946ce3b01700e6",
        ),
        "softline.safetensors": (
            670648,
            "668a17a45df937ddd5d4417247fe0a3aa8feaf4847a53eef0bf23a1b0d3240fa",
        ),
        "span.joblib": (120767, "0fd0a53b342f665388136034d7fcd0157bc4b1ba2076c526ebb269a7eef3102e"),
        "speaker.safetensors": (
            529377416,
            "d612ca59292611dedea7addca06d256688c191c96bdabde0622963ada29d0cda",
        ),
        "tokenizer.json": (
            6724873,
            "0a94ac9a0a02c067bdef25b72ae9f4ee33f48f552e55988d444f6d25eeb1d062",
        ),
        "widths.npy": (33928, "f129423a01af4c70dc63b6d98bae965e1a8d3370d0591d3e7a27cc04ab3eea46"),
    },
    "cohere": {
        "alignment_tokenizer/tokenizer.json": (
            1639617,
            "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587",
        ),
        "alignment_tokenizer/tokenizer_config.json": (
            269,
            "0c661b8af99274bf302673793b8e85ae90050d330a8be42cf121f61c64c75f68",
        ),
        "chat_template.jinja": (
            1921,
            "54a355aeca36937a3152140f93316847497717c68bdcbd534ec0db154812746c",
        ),
        "config.json": (1938, "ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68"),
        "generation_config.json": (
            250,
            "66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4",
        ),
        "model.safetensors": (
            4294823566,
            "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30",
        ),
        "processor_config.json": (
            1187,
            "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773",
        ),
        "special_tokens_map.json": (
            4086,
            "d385b32b139031cd70ae6d5010b6ad47803e4e5e672418a8e2a10353eddb09bf",
        ),
        "tokenizer.json": (
            1816684,
            "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
        ),
        "tokenizer_config.json": (
            4238,
            "9acb489676f6933e83f121cb0974d1f055b283dca5b7bf7c99cc647c7942abc3",
        ),
    },
    "nemotron": {
        "config.json": (1458, "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873"),
        "model.safetensors": (
            396954592,
            "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
        ),
        "processor_config.json": (
            623,
            "91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e",
        ),
    },
    "vad": {
        "cmvn.ark": (1311, "c87f6f13edf0f0ec7535ddfc9cc3387d9268cb234b70182d566c5e2edf3ca473"),
        "model.pth.tar": (
            2368049,
            "63f4fb1b00a6b8607c118dd48efc18d5e40d67d99b7bf9aa7a8d61540cf23d71",
        ),
    },
}

SOURCES["moss"] = (
    "OpenMOSS-Team/MOSS-Transcribe-Diarize",
    "10304d926740cf5a5cee05a268086e3265197910",
)
FILES["moss"] = {
    "README.md": (
        14124,
        "aadaeb9d2d8dc22b21a265b4cc7d57898ea065f0e1e098eb101c2fb0f5014067",
    ),
    "added_tokens.json": (
        707,
        "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680",
    ),
    "chat_template.jinja": (
        4762,
        "8641466a16b184ebaf7c4903391e607cfd532ab937e81a64120628ab79d827f4",
    ),
    "config.json": (
        2335,
        "2b2b7a6e61334152bdd7ecf8a4da3073b4940a097e193d1d2b22093e77535234",
    ),
    "configuration_moss_transcribe_diarize.py": (
        2663,
        "b4d12b0f4609af69b61c2fe3aa5fbaf476af22278369e4540745bc47d1d37892",
    ),
    "generation_config.json": (
        107,
        "e53a4b3ce4f944230cf1ca8fed0c42f4ff0d8c1443eaf98b5315d987334dd9e4",
    ),
    "merges.txt": (
        1671853,
        "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    ),
    "model-00000-of-00001.safetensors": (
        1817113576,
        "9a0ceb4ab7330357db3ff583dba8d83625d5b733b00e1d55d6970e11b07026c4",
    ),
    "model.safetensors.index.json": (
        65401,
        "0345ac5d8f360abe4e9adadb5fecd38e7730052b75f64bb58182818b1544cc36",
    ),
    "modeling_moss_transcribe_diarize.py": (
        15101,
        "a01da90fe1f7cb88942b8c56f443e7b4ecd307ed4b4c356ac08d7503dd7422c1",
    ),
    "preprocessor_config.json": (
        315,
        "ba2e601484abc80f4cded977f9a4fd4a53175b7d35c2f2511f0cfc3a32ad2499",
    ),
    "processing_moss_transcribe_diarize.py": (
        10975,
        "6f228d22d9379e2f6a6830b18ce7336b22da8267547e96e65545d871d7f48766",
    ),
    "processor_config.json": (
        292,
        "a978c2dd54a65b576c3dae4b654fe9bcbac1184c6db2df0afb2c90fcdc872ae7",
    ),
    "special_tokens_map.json": (
        613,
        "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
    ),
    "tokenizer.json": (
        11423222,
        "bcf03774334462d6e34b5005cb11120a62275f146ee2953e68731ecdbce84fbb",
    ),
    "tokenizer_config.json": (
        503,
        "61d04c96104177240688396655ae3f7cf38ce2ea036db867a1d2b6883e27c3d5",
    ),
    "vocab.json": (
        2776833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    ),
}
