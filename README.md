# Diffusion-Based MediaPipe → OpenPose Mapping + Action Recognition

Capstone pipeline, from the **Diffusion-Based Distribution Mapping** block onwards:

```
MediaPipe skeleton (33 joints)
   │
   ├─► Diffusion Model 1 (DDPM, stochastic)  ─┐
   └─► Diffusion Model 2 (DDIM, deterministic)─┤
                                              ▼
                     Loss / Selection Layer (compare & select, no fusion)
                                              ▼
                     OpenPose-aligned skeleton (BODY_25)
                                              ▼
                     Skeletal Action Recognition (ST-GCN, simple actions)
                                              ▼
                     Complex Action Recognition (windowed ST-GCN + transformer)
```

## Files

The keypoints are included in `rawdata/`: `mediapipe_json/` (one MediaPipe JSON per NTU
clip, A001–A060) and `openpose_json/` (one OpenPose BODY_25 JSON per frame, same clips).
`data/ntu/` holds the paired frames. Every script uses these folders by default.

| File | Layer / purpose |
|---|---|
| `skelmap/keypoints.py` | MediaPipe-33 & BODY_25 definitions, heuristic baseline mapping, normalisation |
| `skelmap/diffusion.py` | Joint-token transformer denoiser, cosine schedule, DDPM + DDIM samplers |
| `skelmap/selection.py` | Loss / Selection Layer: oracle (MPJPE) and label-free plausibility energy |
| `skelmap/mapping.py` | Runs both models + selection; MediaPipe frames → OpenPose pixels |
| `skelmap/representation.py` | OpenPose-aligned representation: joint / bone / velocity streams |
| `skelmap/recognition.py` | ST-GCN (simple actions); complex actions as an action graph (graph attention) or transformer |
| `skelmap/datasets.py` | `.npz` dataset loaders |
| `prepare_ntu.py` | **Your NTU MediaPipe JSON + OpenPose JSON → training files** |
| `train_diffusion.py` | Trains DDPM and DDIM mapping models |
| `fit_selector.py` | Fits selection priors and tunes energy weights |
| `evaluate_mapping.py` | MPJPE / PCK: heuristic vs DDPM vs DDIM vs selected vs oracle |
| `extract_mediapipe.py` | Colab: videos → MediaPipe JSON (same format as NTU), skips duplicate videos |
| `prepare_complex.py` | Combo-video JSON → de-duplicated, diffusion-mapped training files |
| `train_simple.py`, `train_complex.py` | Recogniser training; `train_complex.py --model graph` = action-graph model |
| `plot_action_graph.py` | Draws the learned action graphs (nodes, edges, attention) as PNGs |
| `cv_mapping.py` | Cross-validated diffusion mapping: every clip mapped by a model that never saw it |
| `make_combos.py`, `combo_taxonomy.json` | Rebuild all complex-action combos from the NTU keypoints |
| `run_complex.py`, `skelmap/complex_graph.py` | Two-stage complex recognition (ST-GCN → action graph), medical/everyday output, all experiments |
| `medical_sequences.json` | The 100 medical videos and their action order (from the file names) |
| `predict_video.py` | Classify one video: medical/everyday, complex action, sub-action timeline |
| `make_demo_json.py` | Stitch NTU clips into a demo MediaPipe JSON for `predict_video.py` |
| `llm_recognize.py` | LLM stage: Gemini names the complex action from the ST-GCN's sub-action sequence |
| `evaluate_llm.py` | Evaluates the LLM stage on the test videos, side by side with the graph |
| `explain_examples.py` | Graph decision + plain-language explanation for one test video per class (Markdown table) |
| `evaluate_recognition.py` | Cross-domain test: MediaPipe clips → mapping → recogniser |
| `run_pipeline.py` | One clip end to end (accepts your MediaPipe JSON directly) |
| `make_synthetic_data.py`, `skelmap/synthetic.py` | Synthetic data for smoke-testing only |

## Quick start on the NTU data

```bash
pip install -r requirements.txt

# 1. Convert JSON exports → paired frames (split by clip)
python prepare_ntu.py --out data/ntu      # reads rawdata/ by default

# 2. Train both diffusion models  (GPU: use --d-model 128 --layers 4 --epochs 300)
python train_diffusion.py --train data/ntu/pairs_train.npz --val data/ntu/pairs_val.npz \
    --out runs/ntu_mapping --which both

# 3. Fit the selection layer on validation pairs
python fit_selector.py --train data/ntu/pairs_train.npz --val data/ntu/pairs_val.npz \
    --run runs/ntu_mapping

# 4. Evaluate on held-out clips
python evaluate_mapping.py --test data/ntu/pairs_test.npz --run runs/ntu_mapping

# 5. Map any MediaPipe clip → OpenPose (also writes OpenPose-format JSON per frame)
python run_pipeline.py --input "A023_mediapipe_keypoints.json" --image-wh 1920 1080 \
    --run runs/ntu_mapping --out results/A023 --openpose-json
```

Recognition (once enough clips exist, see below):

```bash
python train_simple.py  --train actions_train.npz --val actions_val.npz --out runs/simple
python train_complex.py --train complex_train.npz --val complex_val.npz \
    --simple runs/simple/stgcn_simple.pt --out runs/complex
python evaluate_recognition.py --run runs/ntu_mapping --simple runs/simple/stgcn_simple.pt \
    --simple-test data/ntu/mp_clips_test.npz
```

## Complex action recognition — graph-based (main workflow)

The combo videos were generated by concatenating the 60 NTU clips in every 3- and
4-action permutation of each class (team script; classes in `combo_taxonomy.json`).
Because MediaPipe and real OpenPose keypoints exist for those 60 clips, the combos
are rebuilt from the keypoints. No videos are needed, and every frame's sub-action
is known exactly.

### 1. Cross-validated diffusion mapping (`cv_mapping.py`)
The 60 clips are split into 3 folds. For each fold, a DDIM mapping model is trained
on the other two folds and maps only the clips it never saw, so no generated skeleton
comes from a model trained on that clip's real OpenPose. DDIM only: on held-out data
the selection layer picked DDIM for 98.6% of frames, so selection changes nothing here.
```bash
python cv_mapping.py --out runs/cv_mapping --folds 3
```
`cv_report.json` also gives the mapping error with **all 60 clips held out once**.

### 2. Build the combos (`make_combos.py`)
```bash
python make_combos.py                                         # -> data/combos
python make_combos.py --split-mode k3to4 --out data/combos_k3to4
```
Writes real / generated / heuristic versions of every combo, with identical order.
Taxonomy problems are fixed explicitly:
- `Homecoming_Sequence` and `Full_Undress_Sequence` have the same 4 actions, so all
  48 of their videos are identical. They are merged into one class.
- 24 three-action videos belong to two classes (e.g. A14-A16-A20 is in both
  Outdoor_Departure and Full_Dress_Up). They are dropped.

Result: 22 classes, 948 combos, split per class 70/15/15 by permutation.
`--split-mode k3to4` trains on 3-action videos and tests on 4-action videos (harder).

### 3. Two-stage recognition (`run_complex.py`, `skelmap/complex_graph.py`)
- **Stage 1, skeletal action recognition:** ST-GCN on 32-frame windows (15 fps) of
  the 60 single-action clips, predicting the NTU action. One encoder per skeleton source.
- **Stage 2, complex action recognition (action graph):** each combo is cut into
  windows at real speed (3–16 nodes per video). Node = [ST-GCN embedding, 60 sub-action
  probabilities]. Typed edges: self, next/prev, skip (2 apart), similar (2 nearest).
  Graph attention runs over the edges, then attention pooling, then the class.
  `TransformerHead` is the non-graph comparison.
```bash
python run_complex.py --data data/combos --out runs/complex
python plot_action_graph.py --report runs/complex/results.json --experiment B_real_to_all --out runs/complex/graphs
```
Experiments (3 seeds each, mean ± std):

| | train on | test on | question |
|---|---|---|---|
| A | generated | generated | can complex actions be recognised from generated keypoints? |
| B | real | real / generated / heuristic | can generated keypoints replace real OpenPose? |
| C | heuristic | heuristic | the same without the diffusion step |
| *_transformer | | | graph vs transformer |

**Important limitation:** all combos reuse the same 60 clips (one subject, one camera),
so test videos contain clips seen in training, in new orders and combinations. Results
show recognition of new compositions of seen clips, not generalisation to new people.
That needs NTU clips of other performers.

### 4. Medical vs everyday (`data/combos_med`, `runs/complex_med`)
The recogniser also answers **"is this a medical or an everyday action?"**
- **Medical videos:** the team's 100 medical videos (`medical_sequences.json`; the action
  order comes from each file name, e.g. `medical_001_A043_A045_A048`). They are rebuilt
  from the keypoints and form one class, `Medical_Sequence`.
- **Everyday videos:** the combo script's classes, minus its three classes that contain
  medical actions (Pain_Episode, General_Malaise, Balance_Fall).
- **Medical** = contains any of NTU's medical actions, A041–A049.
- Result: 20 classes (19 everyday + Medical_Sequence), 904 combos (100 medical).
- The graph model has a second output (medical / everyday), trained together with the
  complex-action output. The two categories are weighted equally, because medical is the minority.
```bash
python make_combos.py --medical-list medical_sequences.json --out data/combos_med
python run_complex.py --data data/combos_med --out runs/complex_med
```

### 5. Classify any video (`predict_video.py`)
```bash
pip install mediapipe opencv-python
python predict_video.py --video my_clip.mp4 --compare
```
It runs MediaPipe, then the diffusion model (`runs/final_mapping`, trained on all NTU pairs
except 9 validation clips), then the ST-GCN, then the action graph (`runs/complex_med`,
experiment B: trained on real OpenPose). It prints medical/everyday, the complex action
(top 3) and a sub-action timeline. `--compare` also shows the result with the heuristic
conversion. `--out result.json` saves everything.

Demo without a video: `make_demo_json.py` stitches NTU clips into one MediaPipe JSON:
```bash
python make_demo_json.py A043 A045 A048 --out demo_medical.json
python predict_video.py --json demo_medical.json --compare
```
(These are training clips, so it's a demo, not a fair test.)

### 6. LLM option: Gemini names the sequence (`llm_recognize.py`, `evaluate_llm.py`)
The ST-GCN still names the action in each 2-second window (top 3 guesses with
probabilities). Instead of the action graph, **Gemini** reads that sequence as text and
returns the complex action, medical/everyday, and a one-sentence explanation. Gemini never
sees skeleton numbers.

Setup (free tier: get a key at Google AI Studio):
```powershell
pip install google-genai
$env:GEMINI_API_KEY="your-key"          # once per terminal; never put the key in code
```
Evaluate on the same test videos as the graph and print a side-by-side table:
```powershell
python evaluate_llm.py --sources gen heur            # 132 test videos x 2 = 264 calls
python evaluate_llm.py --sources gen --limit 20      # quick try first
```
On a single video: `python predict_video.py --video my_clip.mp4 --llm gemini`

Notes:
- **Answers are cached** in `runs/llm_cache.json`. If the free daily limit stops a run, run
  the same command later and it continues.
- **Rate-limit errors are retried automatically,** with a 4-second pause between calls
  (`--sleep`).
- **The model name is set in `llm_recognize.py`** (`DEFAULT_MODEL`) or with `--model`.
  Gemini model names change; if you get "model not found", use a current Flash model
  from AI Studio.
- **Free-tier prompts may be used by Google to improve its products.** Only action names
  are sent, nothing personal.
- `--backend mock` is a rule-based stand-in for testing the code without a key. **Its
  numbers are not LLM results.**

### 7. Plain-language explanations: the graph decides, the LLM explains
The **decision** (medical/everyday and the complex action) always comes from the action
graph (94.9% / 98.5%). An explanation step then describes it in 2–3 plain sentences, citing
the short actions detected over time. It never changes the decision.
- `--explain template` (default): rule-based sentences, offline, no API key.
- `--explain gemini`: Gemini writes the explanation (needs `GEMINI_API_KEY`). It is told
  the decision, what that activity consists of, and the detected timeline, and may mention
  only actions that were actually detected.
- When the graph is confident but the short actions don't fit, the explanation says so:
  "the decision rests mainly on the overall movement pattern". Below 0.6 confidence it says
  "please check this result".
```powershell
python predict_video.py --video my_clip.mp4 --explain gemini
python explain_examples.py --explain gemini --model gemini-3.5-flash-lite   # one test video per class -> Markdown table
```
`explain_examples.py` writes `runs/explanations/examples_gen_<explainer>.md`, ready to paste into the report.

### Alternative: end-to-end training on videos
`extract_mediapipe.py` / `extract_mediapipe_colab.ipynb` (videos → MediaPipe JSON),
`prepare_complex.py`, and `train_complex.py --model graph|transformer` (ST-GCN trained
jointly) still work for videos not built from the NTU clips.

## Design decisions worth explaining in the report

- **Common coordinate frame.** Both skeletons are expressed relative to the
  MediaPipe hip midpoint and divided by the MediaPipe torso length. The OpenPose
  target therefore keeps its offset from MediaPipe (hip height, neck position),
  and predictions map back to pixels exactly.
- **Residual target.** The diffusion models generate `(OpenPose − heuristic(MediaPipe)) / s`,
  where `s` is fitted from data. The model learns the *distribution shift*
  between the two detectors instead of relearning the whole body.
  `--target absolute` is available as an ablation.
- **Two genuinely different models.** DDPM and DDIM are separately trained
  denoisers (different seeds). DDPM uses ancestral sampling over all T steps,
  draws K samples and returns the **medoid** (a real sample, not an average).
  DDIM uses 25 steps, η = 0 and a fixed x_T, so the same input always gives the
  same output.
- **Selection, not fusion.** On validation data the oracle picks the lower-MPJPE
  candidate. At inference, a label-free energy decides:
  - bone lengths vs. an OpenPose prior
  - distance to the MediaPipe input after removing the learned systematic offset
  - left/right symmetry
  - temporal jump from the previous frame

  The weights are grid-searched to get as close to the oracle as possible.
- **Masking.** OpenPose joints with confidence 0 are excluded from the loss and
  the metrics.
- **Recognisers train in the OpenPose domain** and are tested on mapped
  MediaPipe skeletons. That cross-domain gap is what the mapping is meant to close.

## Results: cross-validated mapping + complex action recognition

### Diffusion mapping, all 60 clips held out once (`runs/cv_mapping/cv_report.json`)
3-fold cross-validation by clip, DDIM, 5,298 frames. Error in torso lengths (~200 px).

| Method | MPJPE | PCK@0.1 | PCK@0.2 |
|---|---|---|---|
| Heuristic MediaPipe→BODY_25 | 0.0632 | 87.5% | 97.8% |
| **Diffusion (DDIM)** | **0.0532** | **92.5%** | 97.7% |

### Complex action recognition (`runs/complex/results.json`)
22 classes, 948 combos (672 / 138 / 138), action-graph head, 3 seeds, test accuracy %:

| Experiment | Train on | Test: real | Test: generated | Test: heuristic |
|---|---|---|---|---|
| A | generated | — | 99.5 ± 0.3 | — |
| **B** | **real** | 100.0 ± 0.0 | **95.4 ± 1.5** | 89.1 ± 1.2 |
| C | heuristic | — | — | 99.5 ± 0.3 |
| A, transformer head | generated | — | 99.3 ± 0.0 | — |
| B, transformer head | real | 100.0 ± 0.0 | 95.2 ± 0.7 | 88.9 ± 2.8 |

**Harder split: train on 3-action videos, test on unseen 4-action videos**
(`runs/complex_k3to4`, 482 test videos):

| Experiment | Test: real | Test: generated | Test: heuristic |
|---|---|---|---|
| A (gen → gen) | — | 100.0 ± 0.0 | — |
| **B (real → …)** | 100.0 ± 0.0 | **98.0 ± 1.0** | 90.0 ± 4.1 |
| C (heur → heur) | — | — | 100.0 ± 0.0 |

**Ablation: per-window normalisation** (`runs/complex_windownorm`, experiment B):
real 99.5 ± 0.7, generated 88.2 ± 1.7, heuristic 87.7 ± 3.6. Per-window sub-action
accuracy rises (real 56%→65%, generated 45%→51%), but complex accuracy falls. Whole-video
normalisation keeps where the body is (standing vs sitting), and that helps complex actions.

**Reading the results**
- When a model is trained and tested on the same kind of skeleton (A, C), every source
  reaches ~99.5%. Every test combo reuses clips seen in training, so this is easy.
- **B is the informative experiment.** A recogniser trained on real OpenPose loses
  4.6 points on diffusion output but 10.9 on the heuristic conversion. The diffusion
  output is the better substitute for real OpenPose, in every one of 9 seed comparisons
  (random and 3→4 splits, graph and transformer heads).
- Graph vs transformer heads: no meaningful difference on this data.
- Stage-1 window sub-action accuracy on combo test windows (real encoder): real 56%,
  generated 45%, heuristic 42%. Many windows straddle two sub-actions.
- Weakest classes on generated input (B): Approach_Withdraw and Negative_Refusal
  (6 videos each, 1 test video) fail; Object_Transfer 52%. On heuristic input,
  Morning_Grooming falls to 14%.

**Limitations (state them in the report)**
- One subject, one camera, 60 clips. Test combos are new orders and combinations of
  clips seen in training, not new people. Generalisation needs NTU clips of other
  performers (e.g. other P-numbers) for the test set.
- Combos are rebuilt from per-clip keypoints, not extracted from the concatenated
  videos. Only tracking across clip boundaries could differ.
- Cross-validated mapping uses DDIM only. The DDPM + selection path picked DDIM for
  98.6% of frames on held-out data.

### Medical vs everyday (`runs/complex_med/results.json`)
20 classes (19 everyday + Medical_Sequence), 904 combos, 132 test videos (15 medical),
graph model, 3 seeds, test %:

| Experiment | Tested on | Complex action | Medical vs everyday | Medical recall |
|---|---|---|---|---|
| A (gen → gen) | generated | 99.5 ± 0.4 | 100.0 ± 0.0 | 100 |
| **B (real → …)** | real | 100.0 ± 0.0 | 100.0 ± 0.0 | 100 |
| **B (real → …)** | **generated** | **94.9 ± 1.3** | **98.5 ± 1.6** | **100** |
| B (real → …) | heuristic | 84.3 ± 4.6 | 88.4 ± 3.1 | 100 |
| C (heur → heur) | heuristic | 100.0 ± 0.0 | 100.0 ± 0.0 | 100 |

No medical video is missed on any input. The heuristic's errors are false alarms:
everyday videos called medical about 12% of the time, against about 1.5% with diffusion output.

Final diffusion model for `predict_video.py` (`runs/final_mapping`): trained on 51 clips,
with 9 held out for checkpoint selection. Error on those 9: 0.0560 (heuristic 0.0678).

## Earlier results: single train/test split of the mapping (`runs/ntu_mapping/`)

Small model (d_model 64, 3 layers, 120 epochs, CPU). Test set: 9 held-out clips, 987 frames.
Error is in torso lengths (MediaPipe neck→hip distance; about 200 px in these videos).

| Method | MPJPE ↓ | PCK@0.1 ↑ | PCK@0.2 ↑ |
|---|---|---|---|
| Heuristic MediaPipe→BODY_25 | 0.0723 | 0.826 | 0.966 |
| Diffusion Model 1 (DDPM, medoid of 8) | 0.0698 | 0.854 | 0.968 |
| Diffusion Model 2 (DDIM, x_T = 0) | 0.0642 | 0.884 | 0.969 |
| **Selected (label-free selection layer)** | **0.0643** | **0.884** | **0.969** |
| Oracle selection (upper bound) | 0.0636 | 0.885 | 0.969 |

Hardest joints: left heel, left ankle, left big toe, right wrist.

What the experiments showed (validation, 300 frames):

| Sampling choice | MPJPE |
|---|---|
| DDIM from random x_T | 0.0919 |
| DDIM from x_T = 0 (default) | 0.0590 |
| DDPM, 1 sample | 0.0718 |
| DDPM, medoid of 8 (default) | 0.0651 |
| DDPM, mean of 8 (`ddpm_reduce="mean"`) | 0.0582 |

- A constant per-joint offset alone gets 0.057 on validation. Most of the
  systematic MediaPipe→OpenPose shift is therefore a fixed offset, and the rest
  is frame-level detector noise.
- A single diffusion sample includes that noise, so mode-seeking sampling
  (DDIM from x_T = 0, or more DDPM samples) matters for MPJPE.
- The selection layer chooses DDIM for about 98% of frames, and the oracle gain
  is small (0.0643 → 0.0636). With more data and a larger GPU-trained model,
  the gap between the two models should widen.

## Data notes (current NTU export)

- 60 clips: S002 C001 P003 R001, actions A001–A060, one subject, one camera.
  This gives 5,298 paired frames after matching.
- The MediaPipe exports have no visibility channel. Detected frames get visibility 1.
- A002, A003 and A012 have fewer MediaPipe frames than OpenPose frames.
  Frames are paired from 0; alignment was checked, and no offset fits better.
- A050–A060 are two-person actions. The OpenPose person closest to the
  MediaPipe skeleton is used.
- **Recognition cannot be trained on this export.** It has one clip per class,
  and there are no complex-action labels. More NTU clips are needed (other
  subjects, cameras and repetitions), run through OpenPose for training and
  MediaPipe for testing.

## 8. Web UI

```
pip install gradio mediapipe opencv-python
python app.py            # open http://127.0.0.1:7860 in your browser
```
Upload a video (or pick 2-4 NTU actions for a stitched demo) and press **Analyse**. It shows
medical / everyday, the complex action with confidence, the sub-action timeline, an animation of the
MediaPipe input next to the diffusion-generated OpenPose skeleton, and the plain-language explanation
(Offline or Gemini, under Settings). Tick "Also show the rule-based baseline" to compare with the
heuristic conversion. Everything runs on your laptop; nothing is uploaded except the action names sent
to Gemini when you choose the Gemini explanation.
