# Training the Japanese subtitle models

[Segmentwright](../README.md) · [How the Japanese engine works](JAPANESE.md) · [Bundle installation](JAPANESE.md#install-the-private-model-bundle)

This guide describes how to build equivalent models with Japanese audio and timed subtitles you have permission to use. Start with one document and reproduce the arrays below before training on a collection. The public repository contains inference implementations and integrity checks. You supply the corpus, training loop, splits, learned artifacts and calibration. The released engine accepts only its registered bundle. Use a separate training project and a loader for your own manifest.

[Corpus](#build-a-corpus) · [Acoustic features](#extract-the-inputs) · [Encoders](#train-four-independent-encoders) · [Point classifier](#5-point-classifier) · [Screen classifier](#6-screen-classifier) · [Softline](#7-softline) · [Timing](#8-display-time-regressors) · [Export](#export-and-test)

## Training order

```mermaid
flowchart TD
  P["Audio and timed cues"] --> C["Text and labels"]
  C --> A["Speech and syntax"]
  C --> T["Train text models by fold"]
  C --> S["Train on line pairs"]
  T --> O["Held-out scores and vectors"]
  A --> X["Gap and span arrays"]
  O --> X
  X --> G["Gap models"]
  X --> H["Screen tree"]
  A --> F["Timing models"]
  S --> V["Calibrate speaker votes"]
  C --> W["Layout prior"]
  G --> D["Tune on development titles"]
  H --> D
  F --> D
  V --> D
  W --> D
  D --> E["Final evaluation"]
```

Four independently fine-tuned encoders, two tree-based classifiers, a neural boundary model and a group of three regressors make up the eight learned components. The speaker calibrator and layout prior also need fitting. The full-source second transcription and local verification run **after** the initial layout. Keep them out of its training features.

### Pinned public inputs

Use the linked revisions, including their tokenizers and preprocessing code. The links identify the checkpoints. Only ModernBERT is fine-tuned in this recipe. Check [third-party notices](../THIRD_PARTY_NOTICES.md) and the terms of each source before using or distributing artifacts. The MOSS runtime executes local model code. Inspect it before installation.

| Component | Source and revision | License | Role |
| --- | --- | --- | --- |
| Japanese ModernBERT | [SB Intuitions modernbert-ja-130m](https://huggingface.co/sbintuitions/modernbert-ja-130m/tree/28c180b16463ba6f3fa79b48756fbf21586fe23e) | MIT | Base model for the direct, language, C5 context and two-line speaker models, plus shared tokenizer and configuration. Preserve the upstream copyright and license notice with any permitted redistribution. |
| Cohere Transcribe 2.0 | [Cohere Labs](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201) | Apache-2.0 | Forced alignment and acoustic features. |
| Nemotron 3 Diarization | [NVIDIA](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba) | OpenMDW-1.1 | Speaker activity. This is separate from the experimental Nemotron forced aligner. |
| FireRedVAD | [FireRedTeam](https://huggingface.co/FireRedTeam/FireRedVAD/tree/7990aaccc6b7aec1e527743bd30201f2c4a03b8c/VAD) | Apache-2.0 | Speech activity. |
| MOSS-Transcribe-Diarize | [OpenMOSS-Team](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910) | Apache-2.0 | Full-source speech and speaker evidence. The pinned local snapshot includes processor and model code. |
| Kanaria v1.0 | [Parakeet Inc. ONNX](https://huggingface.co/Parakeet-Inc/kanaria/tree/f3a3e7d8d36931e281bebc41764d705b64895339/onnx/v1_0) | Apache-2.0, accompanying NOTICE and MIT attribution | Selective verification. |

For Python 3.12 the Japanese extra pins Transformers 4.57.6, tokenizers 0.22.2, safetensors 0.7.0, NumPy 2.4.6, scikit-learn 1.9.0 and joblib 1.5.3. Use the [project lock](../uv.lock) for the main environment and the [isolated runtimes](JAPANESE.md#install-on-linux) for preprocessing. In particular, keep the Transformers 4 text worker separate from the audio model dependencies. Save Python, PyTorch, tokenizers, NumPy, scikit-learn, joblib and dictionary versions with every run.

## Build a corpus

### Keep three coordinate systems

1. Store the original cue text, cue ID, absolute start and end, line boundaries, speaker tags, colors and explicit dialogue marks. Keep the matching audio edition. Check for cuts, drift and different opening sequences.
2. Construct a modeling string and a map from each surviving Unicode code point to its source cue, line and original offset. Use half-open spans `[i,j)`. A gap `p` follows character `p-1` and precedes character `p`. Include sentinel rows 0 and `n`. Keep an independent mapping for any normalized matching view, including one-to-many expansions.
3. Use seconds relative to the extracted audio start internally. Record the absolute origin separately. Convert to frame indices only at feature extraction. Use the actual audio crop for forced alignment. Never substitute the reference display intervals for token times.

Extract speaker evidence **before** removing annotations. Strip markup, ruby readings, non-dialogue directions and presentation prefixes in the training copy. The training text preparation removes whitespace. At inference, retain the parsed transcript's spaces and punctuation and remove layout newlines. Never apply a speech-matching normalization to exported text. Audit mixed music and dialogue, multi-line annotations and captions with only a partial reading. Dropping an entire mixed cue can move nearby words even if its junction is masked.

Pack whole cues in order. A starting recipe is to break near 160 seconds or 620 characters, or at a gap over 18 seconds. Keep edge cues intact. For a clean core, look for at least 42 seconds, 125 characters and 11 internal screen cuts, Japanese kana coverage above 28% and at most 17% ignored cuts. Check a sample by ear. These filters favor dense dialogue. Separately retain slow scenes, interruptions and single responses for testing. Record omissions, dubious joins, shared audio across titles and unusable spans. A masked gap cannot repair an incorrect alignment.

### Synthetic fixture

These invented cues illustrate the schema. Times are relative seconds. The speaker tags here come from separate metadata.

```json
{
  "work": "fixture", "key": "fixture-01", "audio": "fixture.wav",
  "cues": [
    {"start": 0.3, "end": 2.1, "lines": ["まだ？", "はい"], "voices": ["a", "b"]},
    {"start": 2.4, "end": 4.0, "lines": ["行こう。"], "voices": ["b"]}
  ],
  "text": "まだ？はい行こう。", "wraps": [3], "cuts": [5], "ignore": []
}
```

```python
def labels(text, wraps, cuts, ignore):
    n = len(text)
    assert set(wraps).isdisjoint(cuts)
    assert all(0 < p < n for p in [*wraps, *cuts])
    y = [-100] * (n + 1)
    for p in range(1, n):
        if p not in ignore:
            y[p] = 2 if p in cuts else 1 if p in wraps else 0
    return y

assert labels("まだ？はい行こう。", [3], [5], []) == [
    -100, 0, 0, 1, 0, 2, 0, 0, 0, -100
]
```

A gap immediately before a new screen is a screen cut regardless of line count. The positive screen spans are `[0,5)` and `[5,9)`. The first has wrap offset 3 and a different-speaker target. Neither qualifies for interior timing regression. If a removed cue makes gap 5 unreliable, set its target to −100 and exclude both touching spans from screen supervision. Keep syntactic labels separate from editorial labels. Preserve examples where an utterance continues across a screen and where a line break occurs without a speaker change.

### Split before deriving anything from the collection

Group episodes, retranscriptions, recuts and near duplicates by work. Reserve development, speaker calibration and untouched evaluation groups. Inside training, use a high-confidence audiovisual core for direct, language and timing, original labeled pairs for speaker, a broader set of timed dialogue for downstream classifiers and a larger text pool with layout labels for the context encoder. For the point trees, screen classifier and Softline, cap the broader audiovisual pool at 32 chunks per work and balance by title. A broad text pool still needs trustworthy line and screen boundaries.

```python
# Conceptual loop. Each subset uses the same work-to-fold mapping.
for f in range(4):
    held = {w for w in training_works if fold[w] == f}
    for task, pool in [("direct", core), ("lang", core), ("C5", expanded)]:
        model = train(task, [r for r in pool if r.work not in held])
        for r in downstream:
            if r.work in held:
                cache[r.key, task] = predict(model, r.clean_text)
# Fit upper models again on their full training pools for development and deployment.
```

Cache probabilities **and** context from the excluded-work encoder. Check a unique prediction for each training row, the text digest, length, fold and upstream training membership. Keep audio hashes and chunk origins with the cache. A text-only copy of a held title also leaks information. Fit the vocabulary, scalers and priors on training only. For cross-validating the whole stack, repeat this procedure inside each outer training split. Reusing a single out-of-fold table across outer folds can leak outer validation labels.

## Extract the inputs

Use [frontend.py](../src/segmentwright/resegmentation/integrated/frontend.py), [syntax_worker.py](../src/segmentwright/resegmentation/integrated/syntax_worker.py) and [features.py](../src/segmentwright/resegmentation/integrated/features.py) as executable definitions. The following are per-chunk interfaces. [The worker](../src/segmentwright/resegmentation/ja_worker.py) shows which signals survive the first pass. Let `g=n+1`. Keep separate frame counts for each stream.

| Field | Shape or unit | Construction |
| --- | --- | --- |
| PCM | mono 16 kHz | Signed 16-bit samples divided by 32768 for floating-point input |
| Aligned tokens | `(i,j,start,end,word)` | Transcript span and acoustic times from Cohere CTC |
| `speech` | pairs of seconds | FireRedVAD speech intervals converted to a binary mask on the activity grid |
| `p` | `[T,8]` float16 | Nemotron sigmoid activities at 10 ms, simultaneous slots allowed |
| `wave` | `[W,9]` float16 | 10 ms hops, 640-sample windows for prosody, VAD probability aligned at the edge |
| `co` | `[ceil(samples/1280),1280]` float16 | Cohere encoder hidden state 24, 80 ms stride |
| `x` | `g` dictionaries | Sparse text, time, voice and syntax features per gap |
| `start,end` | each `[n]` | Aligned character times, independent of reference cue times |

For the Cohere states, pad 25,600 samples on the left and pad 350,000 samples on the right. Read 320,000 samples per block, advance 210 output frames, take frames `[20:230]` and trim the concatenation. Preserve the phase of this grid. For the waveform use the high-pass processing in the frontend, then centered semitone pitch, voicing, autocorrelation peak, centered log energy, brightness, spectral centroid, flatness, flux and speech probability in that order.

Check NFKC alphanumeric equivalence of the aligned units and source. For a token covering `[i,j)` at times `[s,e)`, interpolate at `s+(e-s)*(p-i)/(j-i)` for each character edge. Retain the first start and last end across overlapping units. Borrow the next start and previous end for uncovered punctuation, using the other edge if one is missing. Distinguish genuine inter-token edges, shared spans, unreliable times and missing evidence. Compute voice comparisons on 12, 32 and 64 frames on either side. In the syntax object, each token has its source offset `p`, head offset `head`, dependency `dep`, part of speech `pos`, entity IOB tag `ent`, sentence and bunsetsu start flags `sent,bun`, and clause head index `clause`. The acoustic and syntax objects must carry the same SHA-256 of the UTF-8 text. A separate morphological pass supplies inflection and particle evidence. Reproduce these dictionaries with the public builders before vectorizing.

## Train four independent encoders

Start **each** run from the ModernBERT checkpoint above using pretrained weights. [text_worker.py](../src/segmentwright/resegmentation/integrated/text_worker.py) initializes from configuration for inference because it then loads a complete trained state. Copying that constructor without the state would start training from random weights.

### Shared input and optimization contract

For `n>=2` use `m=max(1,ceil((n-96)/256))` windows. Round `linspace(0,max(0,n-352),m)` to the nearest integer. Each window covers at most 352 code points. Give the overlap to the closest window by splitting at `floor((end_left+start_right)/2)`. Use 1 and `n` as outer gap bounds. Skip chunks with no interior gaps in boundary training. Tokenize each window independently using the pinned `tokenizer.json` with special tokens. Pad IDs with 3, mask padding with zero. Check coverage of every character.

```python
# p is local to this window. offsets are half-open character offsets.
L = last_token_covering(p - 1)
R = first_token_covering(p)
dl = min(7, offsets[L][1] - p)
dr = min(7, p - offsets[R][0])
index = [batch_row, L, R, dl, dr]
x = cat([hidden[batch_row, L], hidden[batch_row, R], emb(dl), emb(dr)])
```

`L` and `R` may coincide. A token spanning `[0,3)` contributes both states at gap 1 with offsets 2 and 1. Flatten supervised indices into `[P,5]` int64 for a batch of padded tokens. One shared `Embedding(8,8)` per model yields `512+512+8+8=1040` inputs. Apply Linear(1040,192), LayerNorm, GELU, dropout 0.15 and Linear(192,classes). Use float32 logits under CUDA bfloat16 autocast. Return softmax rows in source order, scattering into `g` rows with zero sentinels for the three continuous-text tasks.

Use fused AdamW with weight decay 0.01, encoder rate `2e-5`, offsets and head `6e-4`, gradient norm limit 1. For zero-based update `t` of `T` multiply both rates by `min(1,(t+1)/max(1,0.08*T)) * (1-0.8*t/T)`. Start the text runs with seed 1216. For direct and language, shuffle windows and train for three epochs in batches of eight. Use the weighted sum of valid cross-entropies divided by the valid weight sum, weighting gaps inversely by the title's supervised position count. Record data order and all RNG states.

### 1. Direct subtitle boundaries

Use clean core windows and the display labels above. Output `direct[g,3]` in keep, line, screen order. Track per-title F1 for screen and for either boundary, sweeping thresholds separately from 0.10 through 0.75 in steps of 0.05. Compare epochs by the mean of the two title averages. Freeze the epoch policy before cross-prediction. The reference recipe uses three passes. For reproducibility use `torch.manual_seed` and a separate NumPy `default_rng` with the run seed for permutations. The screen classifier consumes boundary and screen probabilities at its ends and inside it. A direct prediction does not force a cut.

### 2. Linguistic boundaries

Generate proxy labels from the unbroken text, independently of display labels. At each internal gap take the first matching rule.

| ID | Test |
| --- | --- |
| 3 | Sentence-final punctuation or a syntactic sentence boundary |
| 2 | Clause edge, final particle or terminal inflection |
| 1 | Bunsetsu edge |
| 0 | Otherwise |

Use the final epoch. Save `lang[g,4]`. These labels cover every internal gap, even when a display label is masked. The point model receives the last three probabilities separately. The span model combines classes 2 and 3. Evaluate proxy classification separately from the effect on subtitle boundaries.

### 3. Expanded boundary and context model (C5)

Use the same three display classes as direct on the broader pool. Train for transfer to transcripts with incomplete punctuation. Preserve a clean copy of every record for prediction.

- Select keys whose MD5 integer is odd for training corruption. Seed Python’s `random.Random` with the key, a hyphen and the run seed.
- Walk characters with their following labels. Drop a character with probability 0.72 for `、｡。！？!?…` and 0.012 otherwise. If its following label is nonzero, overwrite the last emitted label with it, including an ignore value. The initial sentinel absorbs a transfer at the start.
- Before a surviving character, independently insert a copy of it, `あ` or `え` with probability 0.012, choosing uniformly. Ignore the inserted gap. Rebuild offsets and windows from the resulting text.
- Weight by the inverse product of augmented record length and title chunk count. Train for `ceil(clean_window_count/8)` batches of eight using the same weighted cross-entropy reduction. Concatenate shuffled augmented passes to fill this budget of one clean pass. Export the final step.

Save `C5[g,3]` and `c5[g,1040]`. The lowercase array holds the concatenation **before** the 192-unit head in float16 with both sentinel rows zero. It carries distinctions lost in the three class scores. It goes to Softline. The probabilities go to Softline and the point trees.

### 4. Speaker relationship

Use original two-line cues. Capture unambiguous speaker tags, colors and leading labels separately per line. Different identified voices, differing reliable colors, two dialogue prefixes or two distinct names support class 1. Equal identified voices, matching non-default colors or matching names support class 0. Ignore conflicts and ambiguous examples. Give strong examples weight 1. Reject same-speaker evidence paired with a second-line-only label. Require one distinct color or voice per side to compare them. Ignore equal default color code 7. For weaker supervision use a label only on line two as positive (0.55), only on line one as negative (0.38), or a left line ending in one of `から けど て ば とか に と の が で を は まで って ながら より も` followed by a right line of at least six characters as negative (0.22). Otherwise abstain. Normalize each class's weight sum to half the total sample count.

Normalize the two strings separately with NFKC, keep alphanumerics, `ー` and `々` and use `あ` for an empty normalized side. Concatenate without a separator, tokenize together and supervise only the join. Use the same offset head with two outputs, seed 65002, three epochs, batch 32 and the batch mean of weighted cross-entropy. Save the final model. Verify with `TextModels.speaker` on both genuine and proposed wraps. Short replies and mid-word cuts are particularly important out-of-distribution tests.

Calibrate on separately reviewed pairs. Use two columns in order, the Nemotron distance from [features.summary](../src/segmentwright/resegmentation/integrated/features.py) and the speaker head’s class-1 probability. For mean activity vectors `a,b` over the aligned left and right lines, normalize each side and use one minus their Bhattacharyya coefficient, attenuated by `min(1,sum(a)/0.25,sum(b)/0.25)`. Use the implementation's handling of silence. Fit StandardScaler and logistic regression (`C=0.15`, `max_iter=500`). Generate calibration scores leaving one title out at a time. Search the minimum score, a value just above the maximum and midpoints between scores by macro F1, breaking ties by precision. Use the 15th percentile of absolute distances from the chosen threshold for the abstention band. Refit on all calibration pairs. Save transform and decision parameters together. Keep raw probability, calibrated relation, uncertainty and visible prefix as distinct fields.

## Build the downstream arrays

Run this CPU smoke test from the checkout with `.venv/bin/python` after installing the [Japanese dependencies](JAPANESE.md#install-on-linux). The appended path provides Fugashi and UniDic. It uses synthetic token times, empty parser output and uniform probabilities. It tests shapes without downloading weights. For training, supply real frontend fields and excluded-work predictions.

Use the builders in [decoder.py](../src/segmentwright/resegmentation/integrated/decoder.py) and [layout.py](../src/segmentwright/resegmentation/integrated/layout.py). Train on valid rows, keeping sentinels in the full arrays for indexing. All column ranges below are zero-based and half-open. Derive column names from the public builders and **your own** training vocabulary. Do not infer ordering from JSON object iteration.

```python
import sys
sys.path.append(".venv/alignment-runtimes/cohere/lib")
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from segmentwright.resegmentation.integrated import decoder, features

text = "まだ？はい行こう。"
g = len(text) + 1
sha = features.digest(text)
s = dict(
    text=text, samples=64000, speech=[[0.3, 2.1], [2.4, 4.0]],
    p=np.zeros((400, 8), "f2"), wave=np.zeros((401, 9), "f2"),
    syntax=dict(sha=sha, tokens=[]),
    acoustic=dict(sha=sha, tokens=[
        (0, 2, 0.3, 1.0, "まだ"), (3, 5, 1.3, 2.1, "はい"),
        (5, 8, 2.4, 4.0, "行こう"),
    ]),
)
for name, classes in [("direct", 3), ("lang", 4), ("C5", 3)]:
    s[name] = np.zeros((g, classes), "f")
    s[name][1:-1] = 1 / classes
# Dimension check only. Substitute your fitted training vocabulary for real use.
columns = [f"dummy_{i:03}" for i in range(584)]
vectorizer = DictVectorizer(dtype=np.float32, sort=False).fit([dict.fromkeys(columns, 1)])

r = decoder.features(s)
p = s["p"].astype("f")
mask = decoder.vad_mask(s["speech"], len(p))
a, b1, b4 = decoder.audio(r, p, mask, s["wave"])
point, summary = decoder.point_input(vectorizer, r, s, (a, b1, b4))
end, length, span = decoder.span_input(r, s, mask)
start = end - length
edge = np.column_stack([b1, b4, a])
clock = np.column_stack([span[:, :91], edge[start], edge[end]])
assert point.shape == (10, 647) and summary.shape == (10, 92)
assert len(end) == 45 and np.isfinite(clock).all()
assert span.shape == (len(end), 103) and clock.shape == (len(end), 277)
```

`change` returns seven values for a two-sided window in order. Take left and right means, left and right population standard deviations, first-half minus second-half mean within each side, then right mean minus left mean. Use the public edge padding. Build the acoustic arrays in the following order.

| Block | Width | Append in this order |
| --- | ---: | --- |
| `a` | 21 | Missing inter-token edge, signed gap, log1p of positive gap, left and right durations, available frames each side capped at 64, change of speech mask for 12 then 32 frames per side |
| `b1` | 58 | For widths 16 then 48, change of each of the first four waveform channels in order, then two duration ratios against the same edge-padded 11-position moving average plus 0.01 |
| `b4` | 14 | Change of the last waveform channel at 16 then 48 |
| `prob` | 6 | `lang[:,1:4]`, `C5[:,1:3]`, sum of the two non-keep C5 columns |

For both classification tasks below use scikit-learn HistGradientBoostingClassifier with binary log loss, learning rate 0.09, minimum 35 samples per leaf, L2 penalty 3, no early stopping and random state 1216. Keep row order deterministic. Use the locked estimator version and its other defaults. These are fixed iteration budgets. Validate the decoded result as well as the classifier.

Use a single gap index across all arrays. A masked target can be represented by −100 in cross-entropy or by a negative sentinel filtered before tree fitting. Never pass it as a class.

### 5. Point classifier

Build a sparse dictionary at every gap with `features.extract`. Include text shape and punctuation, neighboring character grams, morphology, syntax, token timing, VAD and voice summaries. Count each present feature once per supervised gap on the core training set. Freeze this vocabulary before expanding the audiovisual pool. Keep structural keys and frequency-filter left and right one- and two-character grams. For a new vocabulary, choose a minimum count on your own training set. A starting rule is to require at least 28 occurrences and a minimum share of training gaps, then check held-out coverage. Treat the retained names and their order as part of the model. Sort the retained strings, fit a float32 `DictVectorizer(sort=False)` on a dictionary with those keys in that order, ignore unknown keys and zero the raw sentinel rows.

The registered loader expects a sorted array of 585 unique names and removes the unused legacy key `llm.medium`. There is no LLM input to this classifier. With your own `V` retained columns the input has `V+63` columns. Update the dimension contract in your own implementation. Padding or truncating a vocabulary to the same size cannot reproduce column semantics.

| Reference columns | Source |
| --- | --- |
| `0:584` | Vectorized gap dictionary |
| `584:606` | `features.context(r)`, 22 surrounding unit and timing features |
| `606:612` | `prob` |
| `612:647` | `a` then `b4` |

Fit two trees with 180 iterations and at most 31 leaves each. For `N` labeled gaps in `W` works and `n_w` valid gaps in the current work, set `w=N/(W*n_w)`. The first target is `y>0`. On that positive subset use the same row weights and fit `y==2`. If their binary decision functions are `u,t`, the relative scores in keep, line, screen order are

```python
tree = [0, u - softplus(t), u - softplus(-t)]
```

For zero logits, softmax gives `[0.5,0.25,0.25]`. The conditional split prevents the large keep class from dominating the type decision.

The 22 context columns use the nearest surrounding anchors, excluding the current position. An anchor can be a clear voice change, pause or sentence edge. In order these columns are left, right and total lengths, left and right durations, both reading rates, both single-line margins, double-line slack, total interval, delay to the right side, normalized length imbalance, signed gap, relative pause, relative speed, clear-change sum, dual-activity sum, quiet fraction, linguistic category, relative position and reply count. Use `features.context` for the denominator floors and edge padding.

### 6. Screen classifier

Each row represents one whole screen `[i,j)`, independent of how it wraps. Score all lengths 1 through 64 at inference. Key rows by `(j,j-i)`. For the nine-character fixture expect 45 rows and exactly two positive pairs.

**Construct hard negatives.** Let `points=[0,*cuts,n]`. Retain consecutive pairs as positives if the length is legal and no ignored gap is in **closed** `[i,j]`. Rank alternative gaps by twice the signed pause plus clear voice change at 32 frames plus final punctuation plus half each of bunsetsu and morphological edge minus half a blocked morphological join. Missing indicators contribute zero.

```text
for each legal true screen (i,j):
    count its length and observed wrap offset (0 for no wrap)
    take the two highest-ranked interior gaps, preferring balanced halves
    add the observed wrap, if any
    for each resulting gap p add negatives (i,p) and (p,j)
for each unmasked reference cut p with neighbors i,j:
    add the merged screen (i,j)
    on each side of p, find the best interior alternative within six characters
    break ties by proximity and add both resulting spans
deduplicate, subtract every true screen, then filter for legality
```

Order positives lexicographically, then sorted negatives. The resulting `float32` matrix uses `layout.span_rows` followed by `layout.values`. For prefix counts compare the original float16 activity against 0.35 before casting. Count non-speech, simultaneous activity and each slot. `layout.FEATS` and `layout.INSIDE` specify the endpoint and pooled feature order.

| Columns | Contents |
| --- | --- |
| `0:7` | Length, aligned duration floored at 0.01 s, characters/s capped at 40, two chunk-edge flags, start-to-start and end-to-end spans |
| `7:43` | 18 endpoint features at `i` followed by 18 at `j` |
| `43:69` | Maxima of 13 internal columns with zero floor, then their sums, excluding both endpoints |
| `69:79` | Unit count, quiet seconds and ratio, active slot count, overlap seconds and ratio, last internal unit and turn offsets, outside gaps |
| `79:85` | Local speed ratio, largest normalized gap, padded duration and rate, slack to 16 and 32 characters |
| `85:91` | Best internal wrap's two lengths, imbalance and slack, distances to surrounding unit anchors |
| `91:97` | Endpoint pairs for direct any-boundary probability, direct screen probability and language classes 2+3 |
| `97:103` | Internal max and sum of direct any, max screen, max line, max and sum of language classes 2+3 |

Fit one binary classifier with 120 iterations and 15 leaves. Give each title and class the same total weight, `N/(2*W*n_wc)` for `n_wc` examples of that class in that title. Check that both classes exist. Clip decision scores to `[-4,4]` for decoding. A plausible local cut can still create a poor neighboring screen.

### 7. Softline

[Softline and ClipBank](../src/segmentwright/resegmentation/integrated/fusion.py) read four inputs per gap. Reuse the exact `slots_order` and `gather_idx` functions so a slot permutation or a crop edge cannot introduce an accidental speaker identity.

| Input | Preparation | Encoded output |
| --- | --- | --- |
| `summary[g,92]` | `a, b4, VOICE, TIME, LANG, prob` with widths 21, 14, 27, 10, 14, 6. Read named fields in [features.py](../src/segmentwright/resegmentation/integrated/features.py) order with missing values zero | 64 |
| `c5[g,1040]` | Non-affine LayerNorm across the context vector | 32 |
| `[128,18]` per gap | 64 frames before the left end and 64 from the right start, ordered slots, binary speech mask, nine waveform channels | 16 blocks of 32 |
| `[16,1280]` per gap | Eight 80 ms states on each side, non-affine LayerNorm per state, learned projection | 16 blocks of 32 |

Compute summary means and population standard deviations on supervised training rows in float64, floor scales at 0.025, store both as float32 and clip standardized values to ±8. Clamp audio indices to the same chunk. Sort slots by descending activity over the **combined** window, resolving ties by the activity sequence. Multiply slots by 2. Scale the remaining channels by `[2,1/6,1,1,1/2,4,4,4,1,2]`. Reshape each group of eight frames to 144 inputs. Initialize the acoustic projection from `default_rng(1280).standard_normal((1280,32)).astype("f") / sqrt(1280)`.

Each block is linear, LayerNorm, GELU. Omit linear bias on the context, frame and audio blocks. At each step concatenate the frame and projected acoustic outputs, flatten the 16 × 64 result and map 1024 to 64. Concatenate summary, context and audio in that order. Apply a 160-to-96 block and dropout 0.15. Produce three display logits and five auxiliary logits.

**Weak supervision.** Use only training inputs. Each source votes positive, negative or unknown. Mask contradictions. Require at least two agreeing votes and no opposition within each of the first four groups.

| Auxiliary target | Evidence |
| --- | --- |
| Linguistic break | Sentence vs linked or name, final morphology vs blocked, stop vs bad punctuation, reply indicator |
| Pause | Gap ≥0.30 vs ≤0.08 s, silent vs fully voiced 30-frame window centered on the gap |
| Turn | Clear vs unclear at 12, 32 and 64 frames where confidence ≥0.60 and margin ≥0.30 |
| Overlap | Dual activity ≥0.20 vs zero with confidence ≥0.60 at the same scales |
| End | Positive for linguistic break plus pause or turn, negative if all three explicitly vote negative, masked otherwise |

Skip acoustic votes for a missing or weak edge. Mask invalid display rows. Mix two distributions using the fifth auxiliary output. Detach the auxiliary logits for feedback during training. The auxiliary loss still trains the shared layers.

```python
a = auxiliary_logits.detach()
# adjust is Linear(4,6), initialized to zero including its bias
delta = adjust(a[:, :4].sigmoid()).reshape(-1, 2, 3)
z = log_softmax(display_logits[:, None, :] + delta, dim=2)
logp = logaddexp(z[:, 0] - softplus(a[:, 4:5]),
                 z[:, 1] - softplus(-a[:, 4:5]))
```

Start with the point work weights. Multiply line-break weights by 1.5 and renormalize within each title for the display loss. For each auxiliary task separately, zero unknown weights and rescale the eligible original work weights to sum to the total number of valid display positions. Compute the batch mean of weighted display negative log likelihood plus 0.05 times the sum of the five weighted binary cross-entropies with logits.

Train with shuffled valid rows, seed 1216, batch 1024, fused AdamW, decay 0.01 and gradient norm limit 1. Use 0.002 for four epochs, 0.001 for the fifth and 0.0005 for the sixth. Export the final state, including buffers. For inference subtract the keep log probability from all three columns, zero sentinel scores and average with the point scores in log space.

### 8. Display time regressors

Fit three HistGradientBoostingRegressor instances on legal interior reference screens (`0<i<j<n`), excluding spans longer than 64 or touching an ignored gap. Use `[span[:91],edge[i],edge[j]]` with `edge=[b1,b4,a]`, so `91+93+93=277`. This drops all 12 neural span columns. Features depend on aligned speech, never on reference display times.

| Output order | Target in seconds | Objective |
| --- | --- | --- |
| 0 | Reference end minus reference start | Squared error |
| 1 | Reference start minus aligned start of character `i`, clipped to `[-1.6,1.6]` | Absolute error |
| 2 | Reference end minus aligned end of character `j-1`, clipped to `[-1.5,2.5]` | Absolute error |

Use equal total weight per work, 120 iterations, at most 15 leaves, no early stopping, random state 1216 and the locked scikit-learn defaults otherwise. For a reference interval `[1.0,3.2)` and aligned speech `[1.2,3.0)` the target is `[2.2,-0.2,0.2]`. Check signs before training.

[decoder.clock](../src/segmentwright/resegmentation/integrated/decoder.py) clips predicted duration to 0.35–12 s, adds offsets to aligned edges, carries span columns 76 and 81 and blends the predictions with acoustic anchors according to edge reliability. These five values are a timing proposal. Recompute them after a screen change and evaluate the final optimized intervals.

## Decode and calibrate

Build a 65 × 65 histogram `h[d,q]` over legal training screens, with length `d` and wrap offset `q`, including zero. Estimate global wrap odds from wraps divided by available unchosen interior positions. For a valid wrap use a smoothed relative log preference `log((h[d,q]+10*odds)/(h[d,0]+10)/odds)` clipped to ±3. Give no-wrap a zero starting preference. Scale this prior and penalize squared excess of each line over 16. Fit these strengths and the decoder settings on your own development works. Keep the resulting width table with the trained trees. With no observed wraps, collect additional two-line examples or explicitly use a neutral prior in your own decoder to avoid division by zero.

Use `cost_matrix` and `wrap_cost` in [layout.py](../src/segmentwright/resegmentation/integrated/layout.py) and the long-screen adjustment in `decoder.costs`. Let `B[j,d]` be the scaled difference between clipped span evidence and adjusted layout cost. With fused gap scores `z`, initialize `best[0]=0`.

```text
for j in 1..n:
    for d in 1..min(64,j):
        i = j-d
        wrap = max(width[d,0], max over 0<q<d of width[d,q] + z[i+q,line])
        consider best[i] + B[j,d] + wrap
    save the maximizing predecessor and wrap
    if j<n add z[j,screen] - screen_log_odds to best[j]
```

Break ties by ascending length then offset. If any chosen screen exceeds 32 characters, repeat with impossible line widths masked. Otherwise fix cuts and recompute wraps with the hard width limit. Then predict timing, solve the initial clock, classify two-line pairs and protect chunk joins. Follow the [editing and timing procedure](JAPANESE.md#how-the-editor-works) for end-to-end validation.

For your own calibration start with a finite grid of screen penalties and positive span scales. Cache scores and compare complete paths per development title. Then sweep positive timing weights and nonnegative timing credits with screen membership held fixed. Repeat with the editor enabled. Prefer settings that remain useful when any one title is removed. Freeze settings before opening the final evaluation. The original fitted constants, histogram, scalers, calibration examples and search results are private.

## Export and test

The [release manifest](../src/segmentwright/models/pins.py) names 15 files. Use the following grouping to define a separate, versioned export. Model labels in code and filenames below are case-sensitive.

| Files | Contract |
| --- | --- |
| `config.json`, `tokenizer.json` | Same checkpoint and offset behavior for all heads |
| `direct.safetensors`, `lang.safetensors`, `C5.safetensors`, `speaker.safetensors` | Complete state dictionaries under `body`, `offset` and `out`, exact case matters |
| `point-vocabulary.json` | Sorted unique string array following your vectorizer contract |
| `point.joblib`, `span.joblib`, `clock.joblib` | Ordered pair of binary estimators, single binary estimator, ordered triple of regressors respectively |
| `softline.safetensors`, `norm.npz` | Full Softline state and `mean`, `scale` arrays of length 92 |
| `widths.npy` | Numeric 65 × 65 score table, load without pickle |
| `compact-lock.json` | `chosen` identifies `nemo+modern-plain`. Index `params`, `thresholds` and `bands` by that key. Store `features`, `mean`, `scale`, `coef` and `intercept` together in its parameter object |
| `decoder-settings.json` | Exactly four finite JSON floats named `screen_log_odds`, `span_cost_scale`, `time_weight` and `time_credit` with the domains above |

Save SHA-256, byte size, dependency versions, feature schema and training provenance. Verify files before deserialization. Load joblib only from a trusted producer. Never replace registered assets under an existing version or bypass the product verifier.

1. Replay the synthetic labels and a same-token offset case. Check that gap rows cover `1..n-1` exactly once, even across long windows. Confirm probabilities sum to one on internal positions and sentinel contexts are zero.
2. Compare training and inference arrays on the same inputs before fitting. Verify column names as well as dimensions. Swap speaker slots, test silence, an uncovered character and a gap within one token. Require consistent permutation handling or an explicit failure.
3. Reload in a clean process. Compare logits, selected cuts, wraps, display times, speaker uncertainty and final text against pre-export predictions. Include cue edits that force a second timing pass.
4. Score screen and internal line F1 separately. For combined boundaries compare the union of positions once per gap, ignoring type. Report per-work means and pooled counts separately. Match timing on a declared basis such as per-character interval IoU. Track speaker precision, recall and abstention both on fixed pairs and on generated layouts.
5. Compare final displays against the same baseline on continuous audio and separately on difficult excerpts. Count repairs, unresolved defects and new damage to neighbors. Blind the order and source, record acceptability separately from preference, and keep uncertain judgments. A different legal wrap need not be an error.

A compatible implementation can reproduce interfaces, objectives and invariants. Equivalent scores or byte-identical files cannot be inferred from these instructions. Title selection, transcription quality, speaker markup, alignment errors and locally fitted priors all affect the result.
