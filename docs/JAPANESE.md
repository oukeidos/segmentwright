# Classic Japanese subtitle editor

[Segmentwright](../README.md) · [Linux setup](#install-on-linux) · [Architecture](#how-the-editor-works) · [Examples](#five-editing-examples) · [Training guide](ja-training.md)

Select `--segmentation ja-classic` for Japanese speech with a Japanese transcript. This engine needs
a CUDA GPU with bfloat16 support, the pinned Japanese bundle and the local runtimes below.
This checkout requires `ja-integrated` v1.0.2. Its 15 files include the boundary
classifier's vocabulary and the settings used for initial decoding and editor
recalculation. The trained weights and 647 input dimensions are unchanged.
Keep earlier bundles for older checkouts. If you set a model directory
override, point it at the new bundle.

Only accounts with [private repository access](https://github.com/oukeidos/segmentwright-models)
can download release assets. The public source and Python
wheel contain the inference code and SHA-256 manifest. The default [speech and syntax editor](SPEECH_SYNTAX.md), `keep-lines` and `llm` work without this bundle.

## Choose the engine

From the project root, after installation, try a pre-existing transcript first.

```bash
.venv/bin/segmentwright episode.mkv episode.srt --transcript episode.json --segmentation ja-classic
```

For paid Gemini transcription followed by local processing, omit `--transcript`.
To use an installed local ASR worker, replace `--transcript episode.json` with
`--asr haas-ja`, `--asr cohere`, `--asr granite` or `--asr kanaria`.
The engine repairs short chunks on its working copy and keeps original ASR timestamps
in `--artifacts DIR` under `asr/transcript_chunks.json`.
The default for all sources is `speech-syntax`. Select `ja-classic` on the command
line for each run that requires this editor. Saved language settings have no effect.

The language comes from `--language` or the imported document. The default for built-in
transcription is Japanese. Conflicting transcript language declarations are rejected.
Missing models cause an error without switching engines. Use `--segmentation keep-lines`
to keep the supplied lines or `--segmentation llm` to use Ollama for that run.

With the default Gemini source, the integrated engine requests Hydrogen JSON lines. Each chunk's
line breaks are removed before prediction. Text is preserved after transcript parsing.
The integrated worker uses the audio and text within that chunk to choose both line breaks
and screen changes. It uses its own Cohere alignment, timing and seam protection. Standard
onset repair, custom alignment backends and Ollama options do not apply. Empty chunks
produce no cues. Chunks need enough audio for at least 500 ms per cue and 14 characters
per second. Large transcript gaps and chunks spanning long musical sections warrant review.

### Following an integrated run

The CLI writes progress to stderr under the existing Japanese segmentation stage.
The three numbered steps run in order.

1. **Alignment and draft** shows speech alignment by chunk, followed by text
   model loading and draft generation. On Linux the ModernBERT counter advances
   as each model loads. Both passes cover chunks with text. A single chunk has
   an alignment counter only.
2. **MOSS audio analysis** shows loading, then completed windows across the entire
   source, including silent intervals. The count advances after each batch.
3. **Editing and validation** shows transcript matching, speaker candidate review
   by chunk, joint timing, selective Kanaria checks, 3H review and J2 reply trials.
   A Kanaria check can examine multiple audio spans. J2 counts all trials, including
   rejected ones. A skipped check or trial means there were no candidates.

Each step reports elapsed wall time including worker startup and shutdown.
The final speed is source duration divided by total elapsed run time, including
any transcription in this run. For example, `2.00x realtime` means a ten-minute
source took five minutes. The usual success line reports total elapsed time.
The stage numbers, stdout and artifact schemas are unchanged.

### GPU memory and temporary storage

The first worker aligns the audio for all requested chunks before loading the
four ModernBERT models. It uses the Cohere encoder and alignment heads on the GPU
and leaves the generation decoder on the CPU. Local Cohere transcription still
uses the full model for generation. The worker releases unused CUDA blocks
between audio chunks and frees the Cohere and Nemotron models before text
inference. MOSS runs separately over the full recording as before.

The audio pass writes one temporary file per chunk in the worker's private
directory under the run artifacts. These files contain transcript text, timing,
and acoustic features. The draft pass reads and removes each file in order.
Temporary disk use grows with recording length. Peak GPU memory still depends
on individual chunk lengths, the transcription backend and other GPU users.

### Short imported chunks

With `--transcript`, the integrated engine checks the available audio before inference.
For a nonempty chunk below 500 ms or above 14 characters per second it joins the
fewest adjacent chunks needed to meet these minimums, preferring nonempty neighbors
and then shorter spans. It never crosses a gap greater than 50 ms or an intervening
empty chunk. If no feasible group exists, the error identifies the affected chunk.
Individual cue timing after decoding may still require additional time.

The original JSON and ASR cache remain unchanged. With `--artifacts DIR`,
`external_transcript/normalized.json` retains the input boundaries and
`external_transcript/integrated_merges.json` lists each group's original IDs,
timestamps and character counts. The processing manifest uses the first ID in each
group. Direct alignment, Gemma and built-in transcription keep their existing behavior.

## How the editor works

A screen is one SRT cue with a single display interval. A wrap divides that screen into two simultaneous lines. A marker adds a visible dialogue prefix to each line. Those are three different decisions. A short acknowledgment may deserve its own line but too little time may be available to put it on a separate screen.

The editor starts with a timed draft. It then listens for turns that the draft may have hidden, tests local changes against the recording and checks the result with adjacent cues in place. It preserves the parsed text, including spaces and character order. Line breaks and display prefixes are layout.

```mermaid
flowchart TD
  A["Source audio"] --> X["Acoustic features"]
  T["Parsed transcript"] --> X
  T --> L["Syntax and encoders"]
  X --> D["Layout search"]
  L --> D
  D --> F["Timed draft and speaker votes"]
  A --> M["Overlapping MOSS windows"]
  F --> E["Check possible turns"]
  M --> E
  E --> P["Edit and retime"]
  P --> K["Selective Kanaria checks"]
  K --> V["Check for lost speech"]
  V --> R["Review edits and replies"]
  R --> O["Validate final timeline"]
  O --> S["SRT"]
```

Arrows show dependencies. [ja_runtime.py](../src/segmentwright/resegmentation/ja_runtime.py) runs the first GPU worker, releases it, runs MOSS and passes the results to the [CPU editor](../src/segmentwright/resegmentation/editor_worker.py). The full recording crosses chunk boundaries during review. Edits still refer to offsets in the original chunks. A required worker that cannot start stops the job. A valid job can finish without a single accepted speaker edit.

| Question | Evidence | Limit |
| --- | --- | --- |
| Which words may appear? | The selected ASR or imported transcript | Later recognition cannot insert omitted speech |
| Where are these words? | Cohere alignment against the supplied text | A plausible forced match is possible even for a missing word |
| When is someone talking? | FireRedVAD, pitch, energy and voicing | Music, breaths and laughter can look like speech |
| Is another voice active? | Nemotron activity and a text-based speaker judgment | A voice change gives no exact character index |
| What might each voice have said? | MOSS transcription by local speaker channel | Channel numbers can change across windows |
| Does a proposed short split stand up to replay? | Kanaria recognition of left and right audio crops | Different crops of one model can repeat the same mistake |

### From speech to character positions

```mermaid
flowchart TD
  A["Mono audio"] --> V["Speech and prosody"]
  A --> N["Voice activity"]
  A --> C["Cohere"]
  T["Source text"] --> P["Aligned tokens"]
  C --> P
  C --> H["Encoder states"]
  V --> G["Features around each gap"]
  N --> G
  P --> G
  H --> B["Softline"]
  G --> B
```

[Frontend](../src/segmentwright/resegmentation/integrated/frontend.py) uses 16 kHz mono audio. Cohere provides aligned units with text offsets and times. A connectionist temporal classification (CTC) path assigns the ordered text to audio frames, allowing intervening blanks. It checks for speech stranded in gaps, stretched tokens, weak speech support and text crowded into too little audio. A flagged chunk gets a second alignment attempt using the same logits. It also extracts intermediate encoder states at 80 ms intervals. These preserve information about the sound on either side of a proposed break.

A [single character](../src/segmentwright/resegmentation/integrated/__init__.py) has no interior gap. Its timed pieces supply the draft interval directly. A punctuation-only chunk has no lexical alignment target, so the engine preserves its marks on a fallback timeline flagged for review.

A gap at position `p` sits between source characters `p-1` and `p`. Token spans can cover several characters. Punctuation may have no separate sound. [Feature extraction](../src/segmentwright/resegmentation/integrated/features.py) projects spans onto the text, marks actual token edges and records weak timing. Adjacent characters inside a shared token do not provide two independent onset measurements.

FireRedVAD contributes both speech intervals and a probability trace. Nemotron supplies eight local activity channels that can overlap. The editor compares distributions before and after a gap at several time scales. Pitch relative to the clip, voicing, autocorrelation, energy and spectral change help distinguish a continuing phrase from a restart. A pause can support a separate display even when one person says both parts.

### Drafting screens and lines

```mermaid
flowchart TD
  T["Text"] --> D["Direct"]
  T --> L["Language"]
  T --> C["Context"]
  T --> G["Syntax"]
  X["Audio"] --> B["Point trees and Softline"]
  C --> B
  L --> B
  G --> B
  D --> S["Screen tree"]
  L --> S
  G --> S
  X --> S
  S --> P["Screen and wrap search"]
  B --> P
  P --> W["Width limits and timing"]
  W --> R["Speaker scores"]
```

[GiNZA](https://github.com/megagonlabs/ginza) uses Sudachi tokenization for the syntactic analysis. [syntax_worker.py](../src/segmentwright/resegmentation/integrated/syntax_worker.py) supplies token spans, dependencies and phrase and sentence boundaries. Morphological features include endings and particles that should usually stay with their host. [Fugashi and UniDic](https://github.com/polm/unidic-lite) also support reading comparisons during review.

Four [ModernBERT-Ja-130M models](../src/segmentwright/resegmentation/integrated/text_worker.py) have independent weights. Each examines the tokens on either side of a character gap, with offsets inside the tokens. This lets the model score a boundary even if both characters share a subword.

| Model | Training question | Use in the editor |
| --- | --- | --- |
| Direct | Would a subtitler keep, wrap or change screens at this gap? | The screen classifier checks the endpoints and strong breaks hidden inside a proposed screen |
| Language (`lang`) | Does a phrase, clause or sentence end here? | Provides linguistic context to both gap and screen scoring |
| Expanded boundary model (`C5`) | The same display labels as direct, with a broader corpus and perturbed text | Supplies probabilities to the gap models and a dense context vector to Softline |
| Speaker | Do these two lines belong to different voices? | Scores real and hypothetical line pairs together with Nemotron |

The **point trees** first score whether any boundary belongs at a gap, then its type given a boundary. [Softline](../src/segmentwright/resegmentation/integrated/fusion.py) also sees ordered audio frames, encoder states and text context. [The decoder](../src/segmentwright/resegmentation/integrated/decoder.py) expresses both outputs relative to keeping the text together and averages the two log scores equally. A separate **screen tree** judges an entire text span. This catches proposals with plausible endpoints but too much dialogue, a long internal silence or an obvious missed break.

The layout dynamic program (DP) considers spans ending at each character, up to 64 characters during search. It compares no wrap with every single internal wrap, adding a learned length and balance preference, a span score, [layout costs](../src/segmentwright/resegmentation/integrated/layout.py) and the screen-change score. Backtracking yields a sequence covering the text once. Final screens allow one or two lines of at most 16 source characters each. The decoder recomputes wraps for fixed cuts when possible. If a screen exceeds 32 characters it repeats the path search with hard line limits.

For each chosen span the timing regressors estimate duration and two offsets from aligned speech. An [initial timing pass](../src/segmentwright/resegmentation/integrated/timing.py) fits these proposals within each chunk. The speaker classifier scores the actual two-line pairs and can abstain. Once all chunks have been processed, the worker connects the timelines without changing the chosen words or wraps. This draft gives the editor a concrete baseline to restore.

### Listening for hidden turns

```mermaid
flowchart TD
  A["Full audio"] --> M["MOSS turns in each window"]
  M --> P["Project words and readings"]
  M --> R["Raw turn pairs"]
  P --> H["Test candidate joins"]
  R --> H
  D["Draft and activity"] --> H
  H --> S["Score virtual pairs"]
  S --> B["Choose a layout"]
  B --> F["Retime and review"]
```

1. [MOSS](../src/segmentwright/resegmentation/moss_worker.py) listens across the source in 24-second windows at a 12-second stride, fitting the last window to the end. An unfinished decode at the 512-token limit contributes no speaker evidence. A channel change has meaning within a window. Repetition across overlapping windows is a consistency check.
2. [Correspondence](../src/segmentwright/resegmentation/integrated/correspondence.py) aligns the recognized speech against a substring of the original. A forward and reverse edit-distance calculation retains alternative minimum-cost matches and possible gaps. It compares spelling and UniDic readings while retaining kana offsets. A short kanji sequence can be retried when one alternative reading fits uniquely. Poor coverage, missing context, ambiguous repeats, overlaps and conflicting projections weaken or exclude a match.
3. [Evidence collection](../src/segmentwright/resegmentation/integrated/evidence.py) also keeps raw utterance pairs near the aligned token times. It examines gaps inside existing lines as well as actual wraps. A mapped edge, matching adjacent speech, a possible response, activity change or existing break can justify a test. The CPU editor reuses the same speaker weights to score the virtual left and right strings. Its vote and uncertainty are stored alongside acoustic evidence.
4. [Attribution](../src/segmentwright/resegmentation/integrated/attribution.py) checks token boundaries, fragile characters, endings, parts of speech, overlaps and competing continuous phrases. Two mapped sides, repeated matching turns or a brief interruption followed by a return can support a change. A rejected speaker claim can still leave a reason to break the line. An edit may move a short prefix or suffix to an adjacent cue, split a screen, or mark a two-line exchange. Overlapping patches cannot both claim a screen.
5. [Reflow](../src/segmentwright/resegmentation/integrated/reflow.py) considers unchanged unmarked screens separately. It also scores exact token junctions with at least 900 ms of silence in the alignment that the earlier search skipped. Punctuation can stay on the left. A long pause with credible separate utterances can justify two screens without asserting a speaker change. A short reply with strong speaker evidence can justify a split or an unmarked wrap. Contrary evidence, fragile word boundaries and close competing splits favor keeping the draft.

The editor distinguishes **a turn in the sound** from **a turn represented in the text**. A breath, an omitted interjection or a repeated syllable can make the former real and the latter impossible. The editor keeps the given text even when neither the alignment nor the dictionary resolves the ambiguity.

### Replaying a short exchange

[Local checks](../src/segmentwright/resegmentation/local_checks.py) run Kanaria on CPU. [Selection and comparison](../src/segmentwright/resegmentation/integrated/reassess.py) happen after the first proposed edits have been timed.

```mermaid
flowchart TD
  A["Eligible short turn"] --> L["Three pairs of audio crops"]
  L --> C["Compare speech at the join"]
  C --> P["New support"]
  C --> Q["Word split evidence"]
  C --> U["Uncertain"]
  P --> M["Add a marked wrap"]
  Q --> R["Undo an eligible split"]
  U --> K["Keep layout"]
  M --> T["Solve changed layouts again"]
  R --> T
```

The original cue must be unwrapped and unmarked. Require a real token edge, at most 16 source characters on each side and a shorter side of at most three alphanumeric characters. Test an active edit or an unedited candidate with a voice activity change and a confident two-speaker vote. On cues longer than 12 characters, use up to six characters on each side for context.

Cut around the midpoint between the aligned left end and right start. For each `s` in `0, +160, -160` ms, end the left crop at `mid+s` and start the right crop at `mid-s`. This produces a shared cut, an overlap and a gap. The center stays fixed. Normalize the six answers for width and kana, retaining alphanumerics. This comparison uses recognized fragments, while the earlier MOSS mapping can also use dictionary readings.

- **Additional support.** At least two pairs must match the left suffix and right prefix, up to two characters each. The match count for the proposed ownership must beat shifting one character in either direction. Repetition or competing approvals prevents a new marked wrap.
- **Counterevidence.** If the short left fragment keeps recurring at the start of the right recognition, test for an accidental split within one word. Undo requires a left fragment of at most two characters and an exact two-screen replacement of the original span.
- **No decision.** Missing or inconclusive recognition alone leaves the edit in place.

The compact replay check never moves the audio cut freely across multiple candidate spellings. An alignment gap assigned to the wrong letter of a name can still mislead it, especially when the dictionary misses the spoken reading.

When Kanaria supplied the original transcript, the small crops change the acoustic context and what is available at the edges. This can reveal a missed response, but both passes share a model and its errors. Neither can change the original words.

### Timing the edited screens together

```mermaid
flowchart TD
  E["Proposed screen spans"] --> F["Timing predictions"]
  F --> D["Draft times and join chunks"]
  D --> G["Speech and time candidates"]
  G --> J["Find a non-overlapping time path"]
  J --> P["Protect neighboring cues"]
  P --> M["Check margins and newly hidden speech"]
  M --> R["Rollback and re-solve"]
  M --> V["Keep changes"]
```

The layout DP chooses **which words share a screen**. The [joint timing DP](../src/segmentwright/resegmentation/integrated/joint_time.py) chooses **when those screens appear and disappear**. The latter cannot recover a reply that should have had its own screen. This is why each layout change gets its own timing pass.

- **Predict.** The three display-time regressors (`F4` in the code) estimate duration, start relative to the first aligned character and end relative to the last. Blend these offsets with speech anchors according to edge reliability. [Refinement](../src/segmentwright/resegmentation/integrated/refinement.py) reuses the original predictions only for the original form and memoizes recalculation within one source.
- **Propose.** Inspect tokens throughout the screen. Apportion a crossing token by character share, lower the weight of unusually long tokens and look for a distinct speech restart after a stretched prefix. A fragment shared with the next cue alone cannot justify a large jump. Ambiguous final tokens across a long pause may disable the correction. For risky cues combine current times, speech edges, margins, predicted times and neighboring edges into feasible start/end pairs.
- **Choose.** Score speech missed at the start more heavily than at the end. Charge newly uncovered speech separately, even if another word gains coverage. Penalize early display, excessive lingering, poor duration fit and unnecessary motion. The path must respect minimum duration, reading speed, clip bounds and neighboring times. At chunk joins the lower bound per cue is the larger of 500 ms and the time needed at 14 characters/s. If even these minima cannot fit, the timing pass reports an infeasible layout. Extending every cue would expose later dialogue and consume the next cue's reading time.
- **Protect.** Compare against a solution with ordinary cues fixed. For an adjacent restart within the same chunk, a normal cue can give up one silent margin, at most 160 ms or 10% of duration, whichever is smaller, subject to the reading minimum. Keep a trim only if it buys at least 120 weighted milliseconds of coverage. Re-solve after withdrawing unnecessary trims.
- **Replay.** [Margin checks](../src/segmentwright/resegmentation/integrated/margins.py) can rescue a displaced short utterance or correct a late onset supported by recurring MOSS evidence and speech detection. The editor compares proposed changes with the original and a timing-only solution. For example, a VAD-supported token previously almost fully shown and now almost completely lost can trigger withdrawal of a nearby edit and a fresh solve. MOSS can affect the display interval without moving the forced-alignment tokens.

### Final review and rollback

[The review pass](../src/segmentwright/resegmentation/integrated/reassess.py) examines changed blocks between common screen boundaries. It can restore part of the draft while leaving unrelated improvements intact.

| Symptom | Check and action |
| --- | --- |
| A valid turn vanished | A one-character move erased a previous wrap supported by repeated matching turns. Offer the original block again. |
| A lone ending became a reply | A newly marked second line has one normalized character, a short gap and a weak grammatical boundary. Check whether a following cue repeats the ending in context. Restore the block if the evidence fits. |
| A new line has no display during its speech | Require the other line to retain at least 75% coverage and the missing line's tokens to lie at least 400 ms outside the display. Restore the original, or try separate screens for a gap of at least 2.4 s with sufficient text on both sides. |

The editor retimes the trial and withdraws conflicting review changes. A [final reply comparison](../src/segmentwright/resegmentation/integrated/replies.py) then revisits marked pairs separated by at least 800 ms. It tests two actual screens at the same character boundary. A shared screen can reveal the answer even if it covers every spoken word. The comparison charges early disclosure beyond a 350 ms allowance, capped by the pause. Each new cue needs at least 850 ms and at most 13 characters/s. The split must reduce disclosure and overall cost, keep coverage, limit neighboring motion to 160 ms and pass the lead and linger checks.

Rebuild speaker scores for changed pairs. Validate source offsets, line width, exact text including spaces, positive durations, reading limits and non-overlap across chunk joins. The [runtime](../src/segmentwright/resegmentation/ja_runtime.py) checks the final display and writes the paired outputs with recovery on replacement failure. See [reviewing the output](#review-the-output) for the difference between a classifier vote and a visible marker.

## Five editing examples

These invented examples illustrate decisions. They are not measured model outputs. A slash below indicates a simultaneous line break. Separate intervals indicate separate cues.

| Input | What a replay might reveal | Candidate and final check |
| --- | --- | --- |
| `鍵ある？あるよ` | A second voice answers immediately. The source includes the answer. | Test `鍵ある？ / あるよ`, score the virtual pair, then add dialogue prefixes if the voices are sufficiently distinct. Check both lines remain visible. |
| `あした出よう` | A tempting `あ / した出よう` splits a word. The right-hand replay repeatedly starts with `あした`. | Reject the split or undo an eligible two-screen edit. Keep `あした出よう` together. |
| `青い箱です` | Someone else says `えっ` just before the sentence. That sound is missing from the text. | Leave `青い箱です` intact. Cutting off `青` cannot recover the missing response. |
| `閉めた？閉めたよ` | The question ends at 1.5 s and the answer begins at 4.5 s. Showing both at 0.3 s gives the answer away. | Try `閉めた？` at 0.3–1.7 s and `閉めたよ` at 4.4–5.7 s. Recompute coverage, reading speed and neighbor times before accepting. |
| `先に行くね待って` | Moving `待って` earlier would hide the end of `行くね` on the previous screen. | Compare against the protected path. If a silent margin cannot pay for the change, restore the affected boundary and solve again. |

## Why these choices survived comparison

These are qualitative engineering observations from development experiments. Repeated evaluations of the same titles, deliberately difficult excerpts and sparse listener feedback limit how far they generalize. A blind AI preference is separate from a human listening judgment.

| Comparison | What affected the shipped design |
| --- | --- |
| Independent encoders and a shared multitask encoder | Sharing reduced duplication but the direct and expanded boundary tasks missed more of the same opportunities in the tested setup. Independent predictions remained useful in different downstream roles. |
| Larger encoders, byte-based inputs and a single strong boundary encoder | A stronger isolated head or better access to internal token positions did not consistently improve displayed screens. The downstream path can suppress a gain or move the loss to another boundary. |
| Larger trees, wider neural layers and learned weighting | Some improved local classification while losing the benefit after path search or width enforcement. Sweeping separate line and screen weights across held-out titles yielded no stable replacement for equal weighting. |
| Draft signals alone and full-source speech review | The original alignment and activity can agree on a bad assignment. MOSS sometimes locates a response that draft-based screening misses. An overlapping decode can also repeat a false turn. |
| Selective replay and lexical protection | A new acoustic crop sometimes supports a held response or contradicts a word split. Requiring positive evidence for cancellation preserves successful edits when recognition is silent. |
| Reference boundaries and actual playback | Several layouts can be readable. A correct reference cut can still expose a reply early. Review the whole exchange and count repaired, residual and newly introduced defects separately. |

The [training guide](ja-training.md) covers model interfaces, data preparation, calibration and validation. The alternatives above are experimental comparisons. The installed editor has one processing path.

## Install on Linux

Use the [Linux prerequisites](../README.md#installation) and a CUDA GPU
with native bfloat16 support. The default installation covers Japanese
through `speech-syntax`. Choose this optional editor only if you have the
private `ja-integrated` bundle or access to its pinned release.

For GitHub installation, sign in with the [GitHub CLI](https://cli.github.com/)
using an account with read access to `oukeidos/segmentwright-models`.
From a fresh checkout, run the following commands.

```bash
gh auth status
./install --segmentation ja-classic --github
source .venv/bin/activate
segmentwright doctor --segmentation ja-classic
```

To add the editor to an existing environment, run
`segmentwright setup --segmentation ja-classic --github`. For a local
bundle, replace `--github` with `--source /path/to/ja-integrated-1.0.2`.
If the pinned bundle is already installed, omit both options. Setup also
prepares the shared audio models, GiNZA and Kanaria. Select
`--segmentation ja-classic` on each subtitle job.

### Manual runtime setup

Skip this section after automatic setup. Otherwise follow the
[CUDA environment](INSTALLATION.md#main-environment) and
[editor audio library](INSTALLATION.md#editor-audio-libraries) steps.
Reuse compatible Cohere and MOSS libraries from `speech-syntax`.
Add GiNZA in a separate environment.

```bash
uv venv --python 3.12 .venv/alignment-runtimes/ginza
uv pip install --python .venv/alignment-runtimes/ginza/bin/python --require-hashes -r src/segmentwright/runtime_specs/ginza.lock
```

Next, [install and verify the bundle and external dependencies](#install-the-private-model-bundle).
Older installations with the private bundle still need MOSS and the
isolated Kanaria worker.

## Licensing and installation scope

The public package supplies the editor, model manifests and
[third-party notices](../THIRD_PARTY_NOTICES.md). Keep these distinctions in mind
when setting up another machine.

- The 15 private inference files require separate access. Keep these files,
  training data and derived checkpoints out of public packages and images.
- The MOSS snapshot includes executable Python alongside the weights. The
  model card identifies Apache-2.0. The [Apache license](../licenses/Apache-2.0.txt)
  is included in this repository.
- Both the initial Kanaria preset and selective review use the same Kanaria
  v1.0 ONNX files. See the [upstream notice](../licenses/kanaria/NOTICE) and
  [SB Intuitions MIT terms](../licenses/kanaria/LICENSE-MIT-ModernBERT-Ja-70M.txt).
  Kanaria is required for integrated generation even when the transcript
  came from another source.
- Copying a populated cache or an environment into an offline installer
  distributes additional components. Review their terms and include the
  applicable license texts and notices with that distribution.

## Install the private model bundle

For manual setup, name `ja-integrated` explicitly. Use the offline instructions
below if the pinned release is unavailable.
For a published private release, run these commands from the product checkout after
setting up the runtimes. Install the
[GitHub CLI](https://cli.github.com/) and sign in with `gh auth login` if necessary.
The account must have read access to `oukeidos/segmentwright-models`.

```bash
gh auth status
.venv/bin/segmentwright models install ja-integrated --github --external
.venv/bin/segmentwright models verify ja-integrated --external
```

- `--github` uses the GitHub CLI login to fetch the exact release pinned by this product.
  It verifies file sizes and SHA-256 hashes before moving the bundle into the cache.
  A valid existing bundle is reused. An invalid one is left untouched and reported.
- With `ja-integrated`, `--external` installs Cohere, Nemotron diarization, FireRedVAD, MOSS and the
  isolated Kanaria worker. Existing verified installations are reused. For an
  outdated Kanaria environment run `segmentwright models asr install kanaria`.
  MOSS loads custom Python from the verified local snapshot using
  `trust_remote_code=True` offline. Keep the model cache read-only during use.
- `models status ja-integrated` checks sizes. `models verify ja-integrated`
  checks SHA-256 with no downloads.
  The bundle needs about 1.98 GiB and external weights about 6.08 GiB,
  plus Kanaria (about 274 MiB of models), dictionaries and Python packages.
  A completely offline machine must already have these files and the worker
  environments. Verify the weights and run a short integrated job to test the runtimes.

If GitHub returns 404, check which account is active and whether it can read the private
repository. A source archive contains no weights. For a manual or offline installation,
copy all 15 files, including `point-vocabulary.json` and `decoder-settings.json`,
to one directory and point `--source` at it. If the external files are already
installed, the following commands require no network access.

```bash
.venv/bin/segmentwright models install ja-integrated --source /path/to/ja-integrated-1.0.2
.venv/bin/segmentwright models verify ja-integrated --external
```

On POSIX systems the default Japanese cache stores new installations as read-only
files. When a sibling version has a matching read-only file with the expected
SHA-256, the installer can reuse it through a hard link. It keeps a separate
verified copy if hard linking is unavailable. Allow space for a full bundle during
installation. Never edit cached files in place. Custom destinations stay independent.

### Shared external weights

`models install --external` can seed or reuse the shared cache for Cohere and Nemotron
diarization. On their own, `models install --external` and
`models verify --external` cover shared public audio only. Include
`ja-integrated` as shown above for the classic bundle and Kanaria.
Existing Scribe installations can share weights through the unified CLI.
Run the matching share command for each installed preset. New installations use the cache automatically.

```bash
.venv/bin/segmentwright models install --external
.venv/bin/segmentwright models asr share cohere
.venv/bin/segmentwright models asr share haas-ja
```

The cache normally lives in `~/.cache/segmentwright/shared`. It follows `XDG_CACHE_HOME`
or an explicit `SEGMENTWRIGHT_SHARED_MODEL_DIR` set for both processes. The full SHA-256
manifest identifies each set, even across upstream revisions. Treat linked files as
read-only. Hard links save disk space on the same filesystem. If linking is unavailable,
new installations may need their own copies. Model location overrides take priority.
The private Japanese bundle, inference runtimes and Nemotron forced aligner stay separate.

## Model and runtime locations

| Location | Override |
| --- | --- |
| `~/.cache/segmentwright/models/ja-integrated/1.0.2` | `--ja-classic-model-dir` or `SEGMENTWRIGHT_JA_MODEL_DIR` |
| Audio overlay | `SEGMENTWRIGHT_JA_COHERE_LIB` |
| GiNZA interpreter | `SEGMENTWRIGHT_GINZA_PYTHON` |
| Cohere checkpoint | `SEGMENTWRIGHT_COHERE_MODEL` |
| MOSS snapshot | `SEGMENTWRIGHT_MOSS_MODEL` |
| MOSS libraries | `.venv/alignment-runtimes/moss/lib` in the active environment |
| Kanaria worker | `SEGMENTWRIGHT_SCRIBE_LOCAL_HOME` |
| Nemotron diarization snapshot | `SEGMENTWRIGHT_DIARIZATION_MODEL` |
| FireRedVAD checkpoint | `--firered-vad-model-dir` |

Once provisioned, the integrated worker runs offline. With an external transcript, Gemini
and Ollama are both skipped. Use `--no-firered-vad-auto-download` to disable the shared
front end's automatic VAD download on machines with an incomplete cache.

## Review the output

The final `display_marker` decision controls the `- ` prefix on both lines.
The decision can differ from the local model vote. The prefix is
added after layout and timing, so it does not count toward the 16-character dialogue
limit or the reading speed. Pass `--no-speaker-markers` to omit it. Either way,
the only default output is `episode.srt`.

For diagnostics, add `--artifacts run` to the command. The file `run/speakers.json`
records one entry per displayed cue, with the original dialogue before marker formatting.
Times are absolute milliseconds. For a two-line cue, `speaker_count` is 1, 2 or null
when uncertain. Check `needs_review`, `best_guess` and `two_speaker_score` before using
a guess. These are local same/different judgments, not persistent speaker identities.
A single line has no speaker-count judgment. Use `display_marker` for the
editor's decision even if prefixes are disabled in the SRT. Older sidecars
without this key used a count of two and no review flag. Playback does not
require the JSON.

A `timing_warning` of `no_speech_overlap` means speech detection found no overlap.
`no_lexical_target` marks a punctuation-only fallback. Neither is a reason to move
a cue automatically. Music, sound effects and missed speech can mislead the detector.
A missing warning is no guarantee of alignment. Check the audio around pauses and credits.

The same option preserves `run/integrated.json`, with per-chunk
character positions, draft and connected times, and speaker details. Add the chunk's
`offset_ms` to get media time. Diagnostics may include audio and transcript text.

The bundle version tracks the weights. The `engine.editor` field tracks the
editing path. In each nonempty chunk, `edits.original`, `proposed`, `verified`
and `reviewed` describe the initial, edited, Kanaria-checked and reviewed
timelines. The reviewed timeline precedes the final reply check.
Each row stores the start and exclusive end character offsets, the line
break (zero for none), relative start and end in milliseconds and the
speaker marker bit. The final timeline is in `clock` and `cues`.
Each entry in `edits.replies` records the start, turn and exclusive end
character offsets followed by the decision. Only `split` changes the layout.
Other decisions explain why the exchange stayed on one screen.
Inspect `checked`, `kanaria`, `review`, `rollback` and, when present,
`review_rejected` to distinguish checks from accepted changes.

## Reverting a deployment

Keep the previous installation, runtime paths and original transcript until
you have reviewed a representative job. To reproduce the previous engine,
run the prior checkout and its matching environment on that input with a
different output path. Use the private bundle pinned by that checkout.
The versioned cache keeps each bundle in a separate directory.
