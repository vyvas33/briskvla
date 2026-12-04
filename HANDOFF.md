# BriskVLA handoff for writing the 10-623 report

This file is for the Claude that writes our report in Overleaf. It covers the goal, setup, method,
data, training settings, every result so far with exact numbers, what worked and what didn't, open
TODOs, and what is still uncertain.

**Status as of 2026-11-27, ~17:00 EST.**

- §§1–5.4 are the original handoff (2026-11-20): the three `uniform`-hidden-map runs (now named
  `student_8L_alternating_ffn_fused`, `student_8L_alternating`, `student_8L_spread`) and their LIBERO
  success at K = 10 and K = 3.
- **New since then (§5.5–§5.9):**
  - FFN fusion on three more layouts: early, spread, and a new `partial_fuse`.
  - Non-distilled ("shallow", ground truth only) fused models, to check whether fusion needs distillation.
  - Teacher at K = 1.
  - The team's placement, shallow, Shallow-π and K = 1 results.
  - RTX 3080 latency for the teacher and the 8-layer drop students. Fused models have no 3080
    latency yet.
- Results are now collected in a shared registry on Hugging Face (§5.9).
- The naming scheme changed (§1, "Names").

Training curves for every run are in Weights & Biases:
https://forge.coreweave.com/wandb/djonnala-carnegie-mellon-university/briskVLA

W&B groups:

| Group | Runs |
|---|---|
| `k8-fusion` | original main runs |
| `zeroshot` | screening runs |
| `ffn-fusion-best`, `ffn-fusion-v2` | new fused-layout training |
| `ffn-fusion-v2-eval` | their LIBERO evals |
| `haozh_K10_ep20` | Benny's 20-episode reruns |

The run IDs below are the IDs in those URLs (`.../runs/<id>`).

Code lives in the repo `vyvas33/briskvla`. Everything is now merged into the shared branch
`briskvla` (merge `20e7bd10` on 2026-11-24; latest commit `d5b78960`, 2026-11-27). The old personal
branch `devansh/ffn-fusion` (commit `38de1d8e`) is the history for §§1–5.4. Detailed docs:
`project/briskvla/README.md`; top-level summary table: `README.md`.

---

## 1. Goal and setup

**Goal.** Cut the inference latency of SmolVLA, a small vision-language-action model, on the LIBERO
benchmark while keeping its task success. There are two levers:

1. A shallower action expert: fewer of the expert's 16 transformer layers, recovered by distilling
   from the full model.
2. Fewer denoising steps (K) per action chunk: 10 by default, target 3.

**Our new idea (this handoff's focus): FFN fusion for the action expert.** We halve the expert's
depth from 16 to 8 by *merging* pairs of layers instead of dropping layers. Each merged layer keeps
one attention block and **both** FFNs, run in parallel as one wider FFN. As far as our literature
search found, nobody has applied parallel-layer or FFN fusion to a VLA or a flow-matching action head.

**Team and course.** CMU 10-623 (Generative AI) course project. Built on Hugging Face LeRobot. Other
team members' work this builds on:

- `vyvas/student-expert`: `expert_vlm_layers` config, student builder, eval scripts.
- `vyvas/libero-eval`: the teacher LIBERO eval notebook.
- `haozh/distill`: distillation script, layer ablation runner.

**Teacher.** `lerobot/smolvla_libero` on the Hugging Face Hub, pinned to revision
`a24f1f380461b665158d52acd140152c79e8b36d`. It is SmolVLA fine-tuned on LIBERO.

**Benchmark.** LIBERO simulation (MuJoCo) with suites `libero_spatial`, `libero_object`,
`libero_goal` and `libero_10`. Eval settings are fixed in `project/briskvla/run_eval.sh`:

- 10 episodes per task
- seed 1000
- batch of 5 parallel environments
- `empty_cameras=1`
- K = 10 and K = 3
- `n_action_steps=10`: execute 10 of the 50 predicted actions, then replan. The checkpoint default
  of 50 runs the whole chunk open loop and gives much lower success. Every model uses the same value.

**Measurement rule (team decision).** Each metric comes from one machine type, so models can be
compared fairly:

- **Latency:** only on an RTX 3080 Laptop GPU (16 GB; WSL2 Ubuntu 24.04).
- **LIBERO success:** only on Google Colab.
- Latency numbers in §5.1 Tables A–C come from an **RTX 5080 Laptop GPU**. They were used for
  design decisions and are **not** the final numbers for the report. RTX 3080 numbers for the
  teacher and the drop students are in §5.1, Table A′.
- **This rule has drifted for success.** Since 2026-11-25, LIBERO success evals have run on Colab L4,
  Colab A100, the RTX 3080 laptop and Benny's RTX 5070 laptop. The GPU of each row is listed in §5.5–§5.9.
  The eval settings (`run_eval.sh`, seed, episodes, `n_action_steps`) are the same everywhere. But
  sampling noise, and for one run CPU rendering, differ by machine. See §9.

**Names (new scheme, 2026-11-24).** `teacher` or `<role>_<layers>L_<placement>[_<mod>][_<variant>]`:

- `student` = distilled from the teacher.
- `shallow` = **not** distilled: ground-truth flow matching only (`w_gt=1`, other weights 0), or
  `untrained`.
- Placements: `spread` = depths 0,1,4,5,8,9,12,13; `early` = 0–7; `late` = 8–15;
  `alternating` = 0,3,4,7,8,11,12,15.
- `ffn_fused` = merged pair FFNs; `shallow_pi` = Shallow-π loss recipe.

Old names in §§2–5.4 map to the new ones as follows:

| Old name (§§2–5.4) | New name |
|---|---|
| `k8_fuse` | `student_8L_alternating_ffn_fused` |
| `k8_drop` | `student_8L_alternating` |
| `pairs` / `k8_pairs` | `student_8L_spread` (these runs used `hidden_map=uniform`) |
| `first8`, `last8` | `early`, `late` |

Legacy names are still accepted by `--layout`.

---

## 2. Model and architecture

### SmolVLA

SmolVLA (Shukor et al., 2025, arXiv 2506.01844) has two parts:

- **VLM backbone:** SmolVLM2, truncated to 16 layers. It encodes 2 camera images, the language
  instruction and the robot state into a prefix. Its KV cache is computed once per action chunk.
- **Action expert:** a 16-layer Llama-style transformer.
  - Width 720, SwiGLU FFN 720 → 2048 → 720, RMSNorm.
  - Each expert layer is paired with the VLM layer at the same depth. Even depths use **joint
    attention**: action tokens attend to the prefix and themselves. Odd depths use
    **cross-attention**: action tokens attend to that VLM layer's keys and values, whose input
    projections take the VLM's 320-dim KV.
  - Flow-matching time enters through `action_time_mlp`, fused into the action token embeddings,
    not through adaLN.

**Action chunks.** A chunk is 50 actions, padded to 32 dims; LIBERO uses 7 real action dims. It is
generated by K Euler steps of the flow-matching ODE (default K = 10).

**Sizes (counted from the checkpoint):**

| Part | Parameters |
|---|---|
| Whole policy | 450,046,176 |
| Action expert (16 layers) | 98,245,840 |
| Per expert layer: SwiGLU FFN | 4.42M |
| Per expert layer: joint-attention block | 1.84M |
| Per expert layer: cross-attention block | 1.59M |

FFNs are about 70% of the expert's parameters. Weights are bf16, except the cross-attention k/v
projections, which are fp32.

**FLOPs (counted by `latency.py`, batch 1):**

- Prefix: 725.3 GFLOP.
- Teacher denoising step: 11.43 GFLOP. A step re-runs the whole expert, so 10 steps is 114 GFLOP.

### Student layouts (how depth is reduced)

`expert_vlm_layers` lists the depths that keep an expert layer. All 16 VLM layers always run.

- At a depth without an expert layer, the action tokens' hidden state passes through unchanged.
- The attention type is set by depth, not by the layer's index, so a student can keep any mix of
  joint and cross layers.

| Name | Kept depths | Built by |
|---|---|---|
| `pairs` (drop baseline from `haozh/distill`) | 0,1,4,5,8,9,12,13 | dropping layers |
| `k8_drop` (alternate drop) | 0,3,4,7,8,11,12,15 | merging pairs, keeping only one member's FFN |
| `k8_fuse` (**ours**) | 0,3,4,7,8,11,12,15 | merging pairs, keeping both FFNs fused |
| `*_first` variants | 0,2,4,…,14 | keep the first member's attention |
| `*_last` variants | 1,3,5,…,15 | keep the last member's attention |

Every layout above has 4 joint and 4 cross layers.

`alternate` keeps the first member of even pairs and the last member of odd pairs. That gives
depths 0,3,4,7,…; the student still reads VLM layer 15, and the joint/cross mix stays balanced.

`k8_drop` and `k8_fuse` have **identical attention at identical depths** and differ only in the
FFNs, so comparing them isolates the effect of fusion.

### FFN fusion (the method)

**Intuition (residual stream).** Each layer adds its output to a shared residual stream. Two
consecutive FFNs, f_a then f_b, can be approximated by both reading the same input:

    x + f_a(x) + f_b(x + f_a(x))  ≈  x + f_a(x) + f_b(x)

That approximation holds when f_a's update is small compared with x. The FFN Fusion paper (below)
reports that consecutive FFNs in LLMs have low inter-dependency.

**Merging teacher pair (a, b) into one student layer:**

1. Attention, input RMSNorm and attention projections come from the kept member (set by `keep`).
2. FFN: fold each member's post-attention RMSNorm gain g_k into its weights. Then stack the hidden
   units and set the fused RMSNorm gain to 1:
   - `gate = cat([W_gate,k · diag(g_k)])`, stacked along the output dim
   - `up = cat([W_up,k · diag(g_k)])`, stacked along the output dim
   - `down = cat([W_down,k])`, stacked along the input dim

   This gives one SwiGLU with intermediate width 4096, which equals f_a(norm(x)) + f_b(norm(x)).
   The construction is **exact in fp32** (tested to 1e-5). Storing the folded weights in bf16 adds
   one rounding.
3. The new config field `expert_intermediate_size` (4096) records the wider FFN. The forward pass
   itself is unchanged.

**Repeating it:** merging an already merged student works, so 16 → 8 → 4 gives FFN width 8192.
This is tested but not trained yet.

**Resulting sizes:**

| Model | Expert params | Whole policy | Trainable in distillation | FLOP per denoising step |
|---|---|---|---|---|
| Teacher (16 layers) | 98,245,840 | 450,046,176 | n/a | 11.43 G |
| k8 drop (pairs or alternate) | 49,123,280 | 400,923,616 | 50,726,752 | 5.79 G |
| k8 fuse (alternate) | 84,512,720 | 436,313,056 | 86,116,192 | 9.33 G |

"Trainable" is the expert plus the action in/out projections and the time MLP. The VLM and the
state projection are frozen.

**Code:**

- Model change: `src/lerobot/policies/smolvla/{configuration_smolvla,modeling_smolvla,smolvlm_with_expert}.py`,
  which add `expert_intermediate_size`.
- Builder: `project/briskvla/build_student.py`, functions `compress`, `fuse_ffns`, `make_groups`.
  CLI flags `--group --keep --ffn {fuse,drop} --source`.
- (New, 2026-11-26) Additions to the builder and model:
  - `compress_groups` with the `LAYOUT_FUSION_GROUPS` table, used as
    `--layout {spread,early,late,alternating,partial_fuse} --ffn fuse` (see §5.5).
  - A per-layer FFN width field, `expert_intermediate_sizes`, in the config, modeling and
    `smolvlm_with_expert`, for mixed-width students such as `partial_fuse`.
  - Distill resume checks the per-layer widths.
- Tests: `project/briskvla/test_fusion.py` (8 tests, all passing). They check:
  - the fused FFN equals the parallel FFNs (fp32, 1e-5);
  - group = 1 reproduces the teacher;
  - `drop` equals plain layer selection;
  - parameter counts;
  - 16 → 8 → 4;
  - save and reload.

  `test_student.py` and `test_distill.py` also pass.

---

## 3. Dataset

`lerobot/libero` on the HF Hub: 1693 episodes, 273k frames at 10 fps, about 1.9 GB. Each frame has
2 camera views, the robot state, a language instruction and a 7-dim action. This is the same data
the teacher was fine-tuned on.

**Splits:**

| Experiment | Episodes used | Train / held-out |
|---|---|---|
| Main distillation runs (Colab) | all 1693 | 1608 / 85 (random 5%, seed 1000) |
| Zero-shot screening (local) | random subset of 60 (`--max_episodes 60`) | 45 / 15 |

The held-out episodes are only used for `chunk_mse_teacher` and the other validation metrics.
LIBERO success is measured in the simulator, not on this data.

---

## 4. Distillation (training details)

Script: `project/briskvla/distill_student.py`. The teacher is frozen. Its VLM encodes the prefix
once per batch, and teacher and student share that KV cache (they have the identical frozen VLM).

**Losses.** All are computed on the 7 real action dims in normalized action space.

| Loss | Weight | Definition |
|---|---|---|
| Velocity | `w_velocity` = 1.0 | MSE between student and teacher velocity at the same (x_t, t), with SmolVLA's own noise/time sampling |
| Hidden | `w_hidden` = 0.1 | MSE between layer-normalized expert hidden states of the 50 action tokens; student layer j is matched to teacher depth 2j+1 (`--hidden_map uniform`) |
| Output | `w_output` = 1.0 | MSE between student and teacher action chunks sampled from the same noise. Teacher uses 10 Euler steps with no gradients; student uses 10 steps with gradients through all of them |
| Ground truth | `w_gt` = 0.0 | SmolVLA's flow-matching loss against the dataset actions (off) |

With `hidden_map uniform`, each student layer is pulled towards the teacher's state at the end of
its pair, which is the right target for a merged pair. Pairs:

- `pairs`: (0→1, 1→3, 4→5, 5→7, 8→9, 9→11, 12→13, 13→15).
- `k8_fuse` and `k8_drop`: (0→1, 3→3, 4→5, 7→7, 8→9, 11→11, 12→13, 15→15).

**Hyperparameters (main runs, identical for all three).** The optimizer follows the teacher's
`train_config.json`.

| Setting | Value |
|---|---|
| Steps | 5000 |
| Batch size | 8 (no gradient accumulation) |
| Optimizer | AdamW, lr 1e-4, betas (0.9, 0.95), weight decay 1e-10 |
| Schedule | 500 warmup steps, cosine decay to 2.5e-6 |
| Gradient clipping | 10.0 |
| Precision | `--amp` off: no bf16 autocast, parameters keep their checkpoint dtypes (check `distill_student.py` before stating the exact training dtype) |
| Validation | every 500 steps and at step 0, 25 held-out batches (200 chunks), fixed noise |
| Checkpoint selection | `best/` = lowest held-out `chunk_mse_teacher` |
| Seed | 1000 |
| `empty_cameras` | 1 |
| Data loader workers | 3 |

**Compute.**

- One Colab L4 GPU, with all three runs sharing it concurrently.
- About 1.83–1.94 s per step per run, and 5.1–5.9 GB GPU memory per run (fuse is the largest).
- 5000 steps takes about 2.5–3 hours.
- Colab Pro billed about 1.94 compute units per hour for the session.

**Outputs, on Google Drive at `MyDrive/10_Research/BriskVLA/distill/<run>/`:**

- `best/` and `last/` checkpoints
- `metrics.jsonl`: train logs every 50 steps, validation every 500, and a `final` line with latency
- `run_info.json`: all arguments, the held-out episode indices, parameter counts

Built students before training are in `distill/students/{k8_fuse,k8_drop}`.

**Validation metrics:**

- `chunk_mse_teacher`: student chunk vs teacher chunk, both sampled with 10 steps from the same
  noise. This is the main offline metric.
- `chunk_mse_gt`: student chunk vs dataset actions.
- `teacher_chunk_mse_gt`: the teacher's own error vs the dataset actions. It is a floor:
  0.0266 on the 85-episode held-out set, 0.0068 on the 15-episode screening set.

---

## 5. Experiments and exact numbers

### 5.1 Latency profiling (RTX 5080 Laptop; for decisions only, not final)

Setup:

- `project/briskvla/latency.py`, batch 1, one `predict_action_chunk` call.
- 10 warmup calls, then 50–100 iterations × 5 alternating rounds per model; medians reported.
- TF32 on, torch 2.11.0+cu128, CUDA 12.8, driver 595.91.07, CPU Intel Core Ultra 9 285H.
- FFN time is measured with CUDA events around each expert `mlp` module (`--breakdown`).

Raw files are in `outputs/latency/` on the laptop. They are gitignored, so ask the user for them:

- `fuse_vs_drop.json`: teacher, k8_drop, k8_fuse at K = 1, 3, 10.
- `breakdown_teacher.json`: teacher, plus the FFN width sweep.
- `breakdown_k8.json`: teacher and k8_pairs.
- `compiled_teacher.json`: teacher under `torch.compile`.

**Table A: full chunk latency (ms, median). Source: `fuse_vs_drop.json`, one session.**

| Model | K | Total | Prefix | Denoising | FFN time | Non-FFN expert time | FFN share of denoising |
|---|---|---|---|---|---|---|---|
| Teacher | 1 | 40.26 | 30.95 | 9.07 | 0.99 | 8.07 | 10.9% |
| Teacher | 3 | 57.07 | 29.97 | 27.02 | 2.87 | 24.14 | 10.6% |
| Teacher | 10 | 121.49 | 30.23 | 91.14 | 9.42 | 81.69 | 10.3% |
| k8 drop | 1 | 36.88 | 31.96 | 4.82 | 0.51 | 4.30 | 10.6% |
| k8 drop | 3 | 45.39 | 30.94 | 14.29 | 1.46 | 12.83 | 10.2% |
| k8 drop | 10 | 78.55 | 30.60 | 47.82 | 4.73 | 43.13 | 9.9% |
| k8 fuse | 1 | 37.01 | 32.06 | 4.90 | 0.64 | 4.26 | 13.1% |
| k8 fuse | 3 | 46.06 | 31.39 | 14.48 | 1.87 | 12.62 | 12.9% |
| k8 fuse | 10 | 79.28 | 30.68 | 48.46 | 5.73 | 42.72 | 11.8% |

Line fits of total time over K (prefix + per-step):

| Model | Prefix | Per step |
|---|---|---|
| Teacher | 30.60 ms | 9.07 ms |
| k8 drop | 31.87 ms | 4.66 ms |
| k8 fuse | 32.14 ms | 4.71 ms |

Derived (K = 10):

- k8 drop: denoising 1.91× faster than the teacher, total chunk 1.55× faster.
- **k8 fuse: 1.88× faster denoising and 1.53× faster total, while keeping 86% of the expert's
  parameters (84.5M vs 49.1M).**
- Fuse costs only +0.64 ms (+1.3%) of denoising over drop at K = 10, for 72% more expert parameters.

At K = 3 the prefix (~30 ms) dominates. Teacher at K = 3 is 57.07 ms, and k8 fuse at K = 3 is
46.06 ms: **2.6× faster than the teacher at K = 10** (121.49 ms), if the success rate holds.

**Table B: FFN width microbenchmark** (one SwiGLU, hidden 720, 50 tokens, batch 1, bf16; µs per
call). Source: `breakdown_teacher.json`, key `ffn_width_sweep_us`.

| Intermediate width | 2048 (teacher) | 3072 | 4096 (k8 fuse) | 8192 (k4 fuse) |
|---|---|---|---|---|
| µs | 42.56 | 46.82 | 58.34 | 107.25 |
| vs 2048 | 1.00× | 1.10× | 1.37× | 2.52× |

Doubling the width costs 1.37×, not 2×: the action expert at batch 1 is memory/launch bound.
Quadrupling it (k4) costs 2.5×. This supports fusing pairs, and suggests pruning before going to
16 → 4.

**Table C: other latency checks**

| Check | Result |
|---|---|
| Teacher, `breakdown_teacher.json` | K = 10: total 120.09, prefix 30.11, denoising 89.64, FFN 9.54 ms; K = 1: total 40.96 ms |
| k8_pairs, `breakdown_k8.json` | K = 10: total 76.62, prefix 30.15, denoising 46.46, FFN 4.70 ms (teacher in the same session: denoising 88.85) |
| Teacher with `torch.compile`, `compiled_teacher.json` | K = 10: total 117.12, prefix 30.45, denoising 86.61 ms; K = 1: total 41.20 ms. About 3% faster than eager, within run-to-run spread, so **compile gave no meaningful gain** (likely graph breaks in the denoising loop). Fusion does not need to compete with a much faster compiled teacher. |

**Table A′: RTX 3080 Laptop latency (the report machine).**

Source: `outputs/latency/rtx3080_locked.json` on the user's laptop (gitignored).

Setup:

- RTX 3080 Laptop, driver 555.97, SM clock locked at 1410 MHz; WSL2, Ryzen 9 5900HX.
- torch 2.11.0+cu128, TF32 on.
- batch 1, `empty_cameras=1`, 100 warmup calls, 200 iterations × 10 rounds; medians reported.
- Code at commit `bbbff100`.
- Only the teacher and the 8-layer **drop** students were measured. **No fused model has been
  measured on the 3080 yet.**

| Model | K = 1 total | K = 3 total | K = 10 total | Prefix (fit) | Per step (fit) |
|---|---|---|---|---|---|
| Teacher (16L) | 107.65 | 178.00 | 416.59 | 73.81 | 34.34 |
| spread drop (`k8_pairs`) | 93.15 | 131.75 | 256.37 | 76.27 | 18.17 |
| early drop (`k8_first`) | 92.91 | 132.36 | 257.93 | 75.77 | 18.31 |
| late drop (`k8_last`) | 93.06 | 133.31 | 258.87 | 76.08 | 18.40 |

All values are ms. At K = 10, denoising is 336.36 ms for the teacher and 173.76 ms for spread
drop.

- Halving depth gives 1.89× faster denoising per step and 1.62× faster chunks at K = 10.
- The prefix is ~75 ms on the 3080, vs ~30 ms on the 5080. At K = 3, the prefix is ~45% of the
  teacher's time and ~60% of a student's.
- The teacher at K = 3 (178.0 ms) is faster than any drop student at K = 10 (~256 ms).
- A student at K = 3 (131.75 ms) is 3.16× faster than the teacher at K = 10.
- The 5080 FFN breakdown (Table A) predicts a fused 8L model costs only ~1–2% more denoising than
  drop. Confirm this on the 3080 (§8).
- Figure: `project/briskvla/figures/fig_latency_3080.{pdf,png}`.

**Takeaways:**

- About 75% of the K = 10 chunk time is expert denoising (5080). On the 3080 it is 81%.
- Within the expert, FFNs are only ~10%; attention plus per-layer overhead is ~90%. So the
  latency win comes from **halving the depth**, and fusion's extra FFN width is nearly free.
- The prefix (~30 ms) is a fixed floor that neither technique touches.

### 5.2 Zero-shot screening: students before any training (local)

Setup:

- `distill_student.py --steps 0` on the 60-episode subset (45/15).
- Held-out `chunk_mse_teacher`; lower is better; teacher floor vs ground truth is 0.0068.
- Hidden loss here used `same_depth` mapping, but `chunk_mse_teacher` doesn't depend on that.
- Logs: `outputs/zeroshot_*.log` and `outputs/zeroshot/<name>/metrics.jsonl` (laptop, gitignored).

**Table D**

| Keep | k8 drop | k8 fuse |
|---|---|---|
| alternate (0,3,4,7,8,11,12,15) | **0.4967** | 0.6151 |
| first (0,2,…,14) | 0.7612 | 0.7456 |
| last (1,3,…,15) | 0.6009 | 0.6144 |
| `pairs` drop layout (0,1,4,5,8,9,12,13) | 0.3368 | n/a |

Other step-0 validation values:

| Model | velocity | `chunk_mse_gt` |
|---|---|---|
| pairs | 1.645 | 0.343 |
| drop alternate | 3.302 | 0.500 |
| fuse alternate | 4.344 | 0.617 |
| drop first | 2.462 | 0.770 |
| fuse first | 3.538 | 0.752 |
| drop last | 4.834 | 0.602 |
| fuse last | 5.676 | 0.616 |

**Finding:** before training, fusion is **not** better than dropping. It is worse for alternate,
about tied for first and last, and `pairs` is best. The parallel approximation is not accurate
without training. Most likely the FFN's outputs are not small relative to the residual in this
small expert, and attention between the merged members also changes. So fusion's possible value
lies in giving distillation **more capacity**, not a better starting point. That motivated running
full distillation.

### 5.3 Main experiment: 5000-step distillation (Colab, finished)

Setup:

- Three runs with identical settings (§4) on the full dataset, held-out set of 85 episodes.
- Held-out `chunk_mse_teacher` at each validation.
- **Step 0 here is on the full 85-episode held-out set, so it differs from Table D.**

**Table E: held-out `chunk_mse_teacher` vs step** (lower is better; floor 0.0266 is the teacher's
own `chunk_mse_gt`)

| Step | pairs (drop, 49.1M) | k8_drop (alternate, 49.1M) | **k8_fuse (alternate, 84.5M)** |
|---|---|---|---|
| 0 | 0.5842 | 0.6161 | 0.7715 |
| 500 | 0.3044 | 0.3121 | 0.2852 |
| 1000 | 0.1905 | 0.2479 | 0.2529 |
| 1500 | 0.2246 | 0.1623 | 0.2084 |
| 2000 | 0.1537 | 0.1685 | 0.2032 |
| 2500 | 0.1578 | 0.1669 | 0.1585 |
| 3000 | 0.1360 | 0.1410 | 0.1340 |
| 3500 | 0.1400 | 0.1318 | 0.1263 |
| 4000 | 0.1287 | 0.1288 | 0.1238 |
| 4500 | 0.1306 | **0.1279** | **0.1232** |
| 5000 | **0.1280** | 0.1298 | 0.1254 |
| **best (step)** | **0.1280 (5000)** | **0.1279 (4500)** | **0.1232 (4500)** |

The `best/` checkpoint of each run is the bolded step.

**Table F: other held-out metrics at step 5000**

| Run | velocity | hidden | `chunk_mse_gt` |
|---|---|---|---|
| pairs | 0.2468 | 0.1939 | 0.1550 |
| k8_drop | 0.2170 | 0.1781 | 0.1570 |
| k8_fuse | **0.1980** | **0.1487** | **0.1516** |

**Result:**

- k8_fuse ends with the lowest held-out chunk error: best 0.1232, vs 0.1279 for k8_drop and
  0.1280 for pairs. That is **3.7% lower than both drop baselines**, which tie each other.
- It also has the lowest held-out velocity loss (−9% vs k8_drop, −20% vs pairs) and hidden loss
  (−16% vs k8_drop, −23% vs pairs).
- Fuse started worst (0.7715 at step 0 vs 0.6161 and 0.5842) and overtook both by step 3000. It
  led at every validation from step 3500 on.

So fusion gives a worse starting point but a better distilled student, which supports the "extra
capacity helps distillation" hypothesis. Caveats: one seed, validation noise of unknown size, and
the chunk-error gaps are small (≈0.005). Whether this shows up in LIBERO success is untested
(see §9).

Learning-rate decay flattens all three curves after step 4000. Fuse's velocity and hidden losses
were still slowly decreasing at step 5000, so a longer budget might widen the gap. That is untested.

**Local copies.** On the user's laptop, gitignored: `outputs/distill_colab/<run>/{metrics.jsonl,run_info.json}`.

**W&B runs** (all three runs logged 112 records):

| Run | Link |
|---|---|
| pairs | https://forge.coreweave.com/wandb/djonnala-carnegie-mellon-university/briskVLA/runs/34fe51bc |
| k8_fuse | https://forge.coreweave.com/wandb/djonnala-carnegie-mellon-university/briskVLA/runs/00cbd2fd |
| k8_drop | https://forge.coreweave.com/wandb/djonnala-carnegie-mellon-university/briskVLA/runs/87788185 |

The `final` lines' `latency_ms_*` values (e.g. pairs 346 ms, teacher 503 ms) were measured on a
Colab L4 shared by three training processes. They are meaningless as latency and must not be
reported.

### 5.4 LIBERO success (Colab L4, finished 2026-11-20)

Settings, identical for every row:
- `run_eval.sh` with `SUCCESS=1 LATENCY=0`
- 4 suites, 10 tasks per suite, 10 episodes per task, so **100 episodes per suite, 400 per model and K**
- `n_action_steps=10` (replan every 10 of the 50 predicted actions)
- eval seed 1000, batch 5, async envs, `empty_cameras=1`
- teacher `lerobot/smolvla_libero` @ `a24f1f38`; students are the `best/` checkpoints from §5.3
- code at commit `38de1d8e`; MuJoCo rendered on the GPU (EGL)

K is the number of denoising steps at inference. **All students were distilled for K = 10**;
running them at K = 3 is a test of robustness, not a K = 3-trained model (see §8, TODO 4).

**Table G: LIBERO success rate (%), K = 10**

| Model | Expert layers / params | spatial | object | goal | 10 (long) | **avg** |
|---|---|---|---|---|---|---|
| Teacher | 16 / 98.2M | 79 | 91 | 89 | 69 | **82.0** |
| k8_fuse | 8 / 84.5M | 76 | 83 | 85 | 61 | **76.3** |
| pairs (drop) | 8 / 49.1M | 69 | 81 | 81 | 73 | **76.0** |
| k8_drop | 8 / 49.1M | 70 | 81 | 82 | 52 | **71.3** |

**Table H: LIBERO success rate (%), K = 3** (same checkpoints, 3 denoising steps)

| Model | spatial | object | goal | 10 (long) | **avg** | change vs K = 10 |
|---|---|---|---|---|---|---|
| Teacher | 76 | 90 | 89 | 71 | **81.5** | −0.5 |
| k8_fuse | 62 | 73 | 71 | 44 | **62.5** | −13.8 |
| k8_drop | 69 | 63 | 71 | 45 | **62.0** | −9.3 |
| pairs (drop) | 51 | 72 | 66 | 42 | **57.8** | −18.3 |

Raw per-suite results: Drive `10_Research/BriskVLA/eval/<model>_K<k>/<suite>/eval_info.json`
(model names `teacher`, `k8_fuse`, `k8_drop`, `k8_pairs`), with `run_metadata.json` per run and
`eval/summary.json`. Local copy on the user's laptop: `outputs/eval_colab/eval/` (gitignored).

**Noise.** Each suite number is 100 episodes, so its 95% Wilson interval is about ±8–9 points
(e.g. 76% → [66.8, 83.3]). Each average is 400 episodes, about ±4–4.5 points.
- k8_fuse vs k8_drop at K = 10: 305/400 vs 285/400 successes. Two-proportion z ≈ 1.6, p ≈ 0.11.
  This is a consistent trend: fuse is ahead on all 4 suites, by +2 to +9. It is not significant at 5%.
- Single eval seed and single training seed per model.

**What the success numbers say**

1. **At K = 10, fusion beats its matched drop baseline.** k8_fuse and k8_drop keep the same
   attention depths [0,3,4,7,8,11,12,15] and differ only in whether the dropped layers' FFNs are fused in.
   Fuse gains +5.0 points on average, and +9 on the long-horizon libero_10 suite. This agrees with
   the held-out chunk error in Table E.
2. **Fusion does not beat the `pairs` drop layout on success.** 76.3 vs 76.0 is a tie, even though
   k8_fuse had a lower `chunk_mse_teacher` than pairs. pairs' libero_10 score of 73 is above the
   teacher's 69 and is most likely noise. So which layers are kept matters as much as fusing the FFNs.
3. **All 8-layer students are 6–11 points below the teacher at K = 10.**
4. **The teacher barely changes from K = 10 to K = 3 (82.0 → 81.5); every student loses 9–18
   points.** The 16-layer teacher's velocity field tolerates coarse integration. The students were
   only trained to match it at the time steps of a 10-step schedule, and their errors grow when
   integrated in 3 big steps.
   - At K = 3, fuse and drop are tied (62.5 vs 62.0), and pairs drops the most (57.8).
   - Fusion's extra FFN capacity does not buy robustness to fewer steps.
   - So step reduction needs its own distillation (`--student_num_steps 3`), not reuse of
     K = 10 students.
5. Combined with latency (Table A, RTX 5080): the teacher at K = 3 is both faster than a student at
   K = 10 and more successful. On LIBERO, cutting steps on the full teacher is the better trade-off
   than halving depth. Re-check this with RTX 3080 latency before stating it in the report.

**Benny's runs (superseded, see §5.7).** Benny (haozh) has since run full 4-suite evals with the
standard `run_eval.sh` settings. The one known recipe difference from §4 is `--hidden_map same_depth`
(ours used `uniform`). His full results are in §5.7.

### 5.5 FFN fusion on more layouts (distilled students, new 2026-11-26/27)

**Why.** §5.4 showed fusion beats its matched drop control on `alternating`. But `alternating` is a
weak layout, and `spread` and `early` drop students did as well or better (§5.7). This section asks
whether fusion helps the strong layouts too.

**How the new layouts fuse.** Code: `build_student.py --layout <name> --ffn fuse`, table
`LAYOUT_FUSION_GROUPS`. Each entry is (teacher layers merged → kept attention). Every layout below
except `partial_fuse` keeps all 16 teacher FFNs once each.

| Layout | Kept depths | FFN pairs fused into each kept layer | Expert params |
|---|---|---|---|
| `spread` | 0,1,4,5,8,9,12,13 | same-parity pairs: (0,2)→0, (1,3)→1, (4,6)→4, (5,7)→5, … (13,15)→13 | 84.5M |
| `early` | 0–7 | **sequential pairs moved to earlier depths:** depth j keeps teacher layer j's attention but gets FFNs of teacher layers 2j and 2j+1. Example: depth 7 = attn L7 + FFN L14 ∥ FFN L15. | 84.5M |
| `alternating` | 0,3,4,7,8,11,12,15 | consecutive pairs, as in §2 | 84.5M |
| `partial_fuse` (new) | 0,1,2,3,8,11,12,15 | depths 0–3 = teacher layers 0–3 unchanged (FFN 2048); teacher layers 4–7 dropped entirely; (8,9)→8, (10,11)→11, (12,13)→12, (14,15)→15 fused (FFN 4096). 12 of 16 FFNs kept. | 66.8M |

Notes on the code:

- An earlier version of `early` fused (j, j+8) → j (commit `e2826e2a`). It was replaced by the
  sequential pairing in `1b50ae77`. **The `early` models on HF use the sequential pairing.**
- `partial_fuse` needs per-layer FFN widths. This is a new config field,
  `expert_intermediate_sizes`, added in `1b50ae77`.

**Training.** Same recipe as §4 (5000 steps, batch 8, lr 1e-4, loss weights 1/0.1/1/0, seed 1000,
1608/85 split, `best/` by `chunk_mse_teacher`), except **`hidden_map=same_depth`**. That matches the
team's drop students in §5.7, so `spread` and `early` are clean fused vs drop comparisons. It does
**not** match §5.3/§5.4, which used `uniform`.

Runs used one Colab L4. Checkpoints are on HF as `briskVLA/<name>`.

| Model | Train commit | W&B training run | Best held-out `chunk_mse_teacher` (step) |
|---|---|---|---|
| `student_8L_spread_ffn_fused` | `e2826e2a` | `ec9d3b16` | 0.1275 (5000) |
| `student_8L_early_ffn_fused` | `1b50ae77` | `625bf8ee` | 0.1829 (4000) |
| `student_8L_partial_fuse` | `1b50ae77` | `13caac41` | 0.1287 (4000) |

**Table I: LIBERO success (%), distilled, `hidden_map=same_depth`, 100 episodes per suite.**

Drop rows are the team's runs from §5.7. A second number after "/" is the 300-episode pooled
average, or 200 episodes for K = 3.

| Model | Expert params | K | spatial | object | goal | 10 | **avg** | Eval GPU |
|---|---|---|---|---|---|---|---|---|
| Teacher | 98.2M | 10 | 79 | 91 | 89 | 69 | **82.0** | L4 |
| **early + FFN fusion** | 84.5M | 10 | 79 | 89 | 82 | 69 | **79.75** | A100 |
| early drop | 49.1M | 10 | 79 | 87 | 83 | 64 | 78.2 / 78.3 | L4 / 5070 |
| spread + FFN fusion | 84.5M | 10 | 75 | 80 | 75 | 63 | 73.25 | 3080 |
| spread drop | 49.1M | 10 | 78 | 79 | 79 | 75 | 77.8 / 78.3 | L4 / 5070 |
| partial_fuse | 66.8M | 10 | 74 | 82 | 76 | 54 | 71.5 | A100 |
| Teacher | 98.2M | 3 | 76 | 90 | 89 | 71 | **81.5** | L4 |
| early + FFN fusion | 84.5M | 3 | 28 | 31 | 33 | 20 | **28.0** | A100 |
| early drop | 49.1M | 3 | 68 | 42 | 52 | 52 | 53.5 / 54.1 | L4 / 3080 |
| spread + FFN fusion | 84.5M | 3 | 42 | 28 | 50 | 25 | **36.25** | 3080 |
| spread drop | 49.1M | 3 | 55 | 64 | 71 | 49 | 59.8 / 58.5 | L4 / 5070 |
| partial_fuse | 66.8M | 3 | 57 | 62 | 69 | 42 | 57.5 | A100 |
| Teacher | 98.2M | 1 | 79 | 85 | 88 | 68 | **80.0** | 3080 |
| early + FFN fusion | 84.5M | 1 | 80 | 72 | 76 | 65 | 73.25 | A100 |
| early drop | 49.1M | 1 | 88 | 73 | 73 | 59 | 73.2 | L4 |
| spread + FFN fusion | 84.5M | 1 | 69 | 76 | 76 | 65 | 71.5 | 3080 |
| spread drop | 49.1M | 1 | 70 | 74 | 78 | 57 | 69.8 | L4 |
| partial_fuse | 66.8M | 1 | 66 | 75 | 81 | 63 | 71.25 | A100 |

W&B eval run IDs:

| Model | K = 10 | K = 3 | K = 1 |
|---|---|---|---|
| early fused | `b8bfab2c` | `18bfa32d` | `6a730814` |
| spread fused | `394ab741` | `d8df5793` | `36cbe3ed` |
| partial_fuse | `7683c579` | `a90b206f` | `8f8236e3` |
| teacher | n/a | n/a | `cabb1ebe` |

**What this says**

1. **Fusion's effect depends on the layout, with distillation.** At K = 10, fused minus drop is:
   - early: +1.5 (noise);
   - alternating: +5.0 (§5.4, `uniform`, p ≈ 0.11);
   - spread: −4.5 (293 vs 311 of 400, z ≈ 1.5, p ≈ 0.14).

   None of these is significant on its own. "Fusion always helps" is **not** supported.
2. `student_8L_early_ffn_fused` is the best 8-layer model at K = 10 (79.75), 2.25 below the
   teacher. It is tied within noise with plain early drop.
3. **Distilled fused students collapse at K = 3:** early 28.0, spread 36.25. Yet they are fine at
   K = 1 (73.25, 71.5) and K = 10. The distilled drop students show a milder version of the same
   non-monotonic pattern (early drop: 53.5 at K = 3 vs 73.2 at K = 1). Shallow (non-distilled)
   models and the teacher don't show it (§5.6).
   - This is unexplained. It may come from the output loss, which trains through a 10-step
     trajectory.
   - **Check for an eval or config issue before reporting it** (§8).
4. `partial_fuse` does not beat the simpler layouts (71.5 at K = 10).
5. The offline metric disagrees with success again. Early fused has the worst held-out
   `chunk_mse_teacher` of the three (0.183) but the best success.

### 5.6 Fusion without distillation ("shallow" fused models, new 2026-11-25/27)

**Why.** Does fusion only help because distillation can use the extra capacity, or does it also
help with plain ground-truth training?

**Training.** Same recipe as §4, but loss weights `0 / 0 / 0 / 1`: ground-truth flow matching only.
`hidden_map` is irrelevant at w_hidden = 0. `best/` is still selected by held-out
`chunk_mse_teacher`.

All runs used a Colab L4. `shallow_8L_alternating` was resumed from step 1000 after a VM loss.

| Model | W&B training run | Best `chunk_mse_teacher` (step) |
|---|---|---|
| `shallow_8L_alternating_ffn_fused` | `a3c01929` | 0.1593 (4500) |
| `shallow_8L_alternating` | `e2174348` | 0.1701 (4000) |
| `shallow_8L_spread_ffn_fused` | `50c80c57` | 0.1565 (4000) |
| `shallow_8L_early_ffn_fused` | `7f9febb7` | 0.2646 (5000) |
| `shallow_8L_partial_fuse` | `24a6ec92` | 0.1678 (5000) |

**Table J: LIBERO success (%), shallow (no KD), 100 episodes per suite.**

Drop rows for early and spread are the team's runs (§5.7), with the pooled 300-episode average
(200 episodes for K = 3) after "/".

| Model | K | spatial | object | goal | 10 | **avg** | Eval GPU |
|---|---|---|---|---|---|---|---|
| alternating + fusion | 10 | 73 | 79 | 82 | 54 | **72.0** | L4 |
| alternating drop | 10 | 61 | 73 | 68 | 53 | 63.75 | L4 |
| early + fusion | 10 | 78 | 92 | 75 | 71 | **79.0** | A100 |
| early drop | 10 | 75 | 87 | 74 | 67 | 75.8 / 75.5 | L4 / 5070 |
| spread + fusion | 10 | 67 | 78 | 76 | 59 | 70.0 | 3080 |
| spread drop | 10 | 62 | 79 | 78 | 69 | 72.0 / 71.7 | L4 / 5070 |
| partial_fuse | 10 | 64 | 75 | 76 | 55 | 67.5 | A100 |
| alternating + fusion | 3 | 77 | 83 | 83 | 61 | **76.0** | 3080 |
| alternating drop | 3 | 70 | 87 | 78 | 49 | 71.0 | 3080 |
| early + fusion | 3 | 73 | 89 | 82 | 69 | 78.25 | A100 |
| early drop | 3 | 85 | 79 | 78 | 74 | **79.0** / 78.5 | L4 / 3080 |
| spread + fusion | 3 | 69 | 76 | 76 | 61 | 70.5 | 3080 |
| spread drop | 3 | 66 | 84 | 77 | 71 | 74.5 / 75.4 | L4 / 5070 |
| partial_fuse | 3 | 69 | 77 | 76 | 60 | 70.5 | A100 |
| alternating + fusion | 1 | 67 | 80 | 79 | 55 | 70.25 | L4 |
| alternating drop | 1 | 72 | 79 | 80 | 47 | 69.5 | L4 |
| early + fusion | 1 | 80 | 78 | 78 | 62 | 74.5 | A100 |
| early drop | 1 | 78 | 81 | 81 | 66 | **76.5** | L4 |
| spread + fusion | 1 | 69 | 82 | 73 | 60 | 71.0 | 3080 |
| spread drop | 1 | 66 | 81 | 74 | 66 | 71.8 | L4 |
| partial_fuse | 1 | 61 | 70 | 77 | 60 | 67.0 | A100 |

W&B eval run IDs:

| Model | K = 10 | K = 3 | K = 1 |
|---|---|---|---|
| alternating fused | `75209064` | `b4c4d131` | `b3d13eb2` |
| alternating drop | `0f1aeccf` | `98d75ab3` | `c67a1789` |
| early fused | `5eabe2fb` | `9f581d7a` | `930c1ddc` |
| spread fused | `f5f2d8e3` | `a0978512` | `4c837330` |
| partial_fuse | `c413ad5f` | `d144fb40` | `2a31cdf7` |

**What this says**

1. **Fusion helps most where the drop layout is weak:**
   - alternating: +8.25 at K = 10 (288 vs 255 of 400, z ≈ 2.5, p ≈ 0.01). This is the **only
     fusion gain that is significant at 5%** so far, but it is still one seed.
   - alternating: +5.0 at K = 3 (p ≈ 0.11).
   - early: +3.2 at K = 10 (p ≈ 0.3).
   - spread: −2.0 at K = 10.

   At K = 1 and for early/spread at K = 3, fused and drop are within noise.
2. **Shallow models don't collapse at small K.** Shallow early fused gives 79.0 / 78.25 / 74.5 at
   K = 10 / 3 / 1. This contrasts with the distilled students (§5.5, point 3).
3. Shallow early fused (79.0) is about equal to distilled early fused (79.75) at K = 10. For this
   layout, distillation adds almost nothing at K = 10 and hurts badly at K = 3.

### 5.7 Team results: placement, distillation vs shallow, Shallow-π (Benny / haozh)

Settings and source:

- Source: `project/briskvla/README.md` "Results" and the HF registry (§5.9).
- Training: 5000 steps, batch 8, `hidden_map=same_depth`, loss weights 1/0.1/1/0 for `student`,
  0/0/0/1 for `shallow`.
- Eval: standard `run_eval.sh` settings.
- The 100-episode runs used Colab L4. Pooled reruns used Benny's RTX 5070 laptop under WSL with
  **CPU rendering** (`LIBGL_ALWAYS_SOFTWARE=1`, llvmpipe) and batch 2, or the RTX 3080 host.

**Table K: LIBERO success (%), 100 episodes per suite.** † = average pooled over 300 episodes per
suite: the 100-episode run plus a 20-episode-per-task rerun. Both use seed 1000, so init states 0–9
were run twice.

| Model | K | spatial | object | goal | 10 | avg | pooled avg † |
|---|---|---|---|---|---|---|---|
| student early | 10 | 79 | 87 | 83 | 64 | 78.2 | 78.3 |
| student spread | 10 | 78 | 79 | 79 | 75 | 77.8 | 78.3 |
| student late | 10 | 67 | 82 | 78 | 56 | 70.8 | |
| shallow early | 10 | 75 | 87 | 74 | 67 | 75.8 | 75.5 |
| shallow spread | 10 | 62 | 79 | 78 | 69 | 72.0 | 71.7 |
| shallow late | 10 | 63 | 66 | 75 | 48 | 63.0 | |
| student early | 3 | 68 | 42 | 52 | 52 | 53.5 | |
| student spread | 3 | 55 | 64 | 71 | 49 | 59.8 | |
| student late | 3 | 53 | 66 | 69 | 45 | 58.3 | |
| shallow early | 3 | 85 | 79 | 78 | 74 | **79.0** | |
| shallow spread | 3 | 66 | 84 | 77 | 71 | 74.5 | |
| shallow late | 3 | 56 | 71 | 77 | 47 | 62.8 | |
| student early | 1 | 88 | 73 | 73 | 59 | 73.2 | |
| student spread | 1 | 70 | 74 | 78 | 57 | 69.8 | |
| student late | 1 | 59 | 74 | 69 | 46 | 62.0 | |
| shallow early | 1 | 78 | 81 | 81 | 66 | 76.5 | |
| shallow spread | 1 | 66 | 81 | 74 | 66 | 71.8 | |
| shallow late | 1 | 57 | 67 | 60 | 52 | 59.0 | |

The 200-episode reruns alone are in the registry. At K = 10: student spread 78.5, student early
78.25, shallow early 75.4, shallow spread 71.5. At K = 3: student early 54.1, student spread 58.5,
shallow early 78.5, shallow spread 75.4.

**Shallow-π** (`student_*_shallow_pi`: loss weights 1 / 0.1 / 0 / 1, i.e. teacher velocity +
hidden + ground truth, no output loss).

`libero_spatial` only, from the README:

| Model | K = 10 | K = 3 | K = 1 |
|---|---|---|---|
| spread | 63 | 72 | 64 |
| early | 67 | 74 | 79 |
| late | 55 | 56 | 60 |

Object / goal / 10 from separate registry runs (5070 laptop):

| Model | K | object | goal | 10 |
|---|---|---|---|---|
| spread | 10 | 84 | 74 | 66 |
| spread | 3 | 82 | 74 | 62 |
| early | 10 | 79 | 74 | 69 |
| early | 3 | 90 | 77 | 69 |

The spatial suite for these runs is missing. The registry "avg" for them divides by 4, so ignore it.

**Untrained** models (built, not trained), spatial K = 10: spread / early / late = 3 / 0 / 0 %.

**Batch-size check (Benny, 2026-11-27).** Rows `bt_*` in the registry: the student early model at
4 episodes per task. Batch 2 gave spatial 80, batch 4 gave spatial 77.5 and libero_10 77.5. That is
too few episodes to conclude anything.

**What this says**

- Placement matters a lot: early ≈ spread > late, with and without distillation.
- Distillation helps at K = 10 (+2.4 early, +5.8 spread, +7.8 late) but **hurts at K = 3**
  (−25.5 early, −14.7 spread, −4.5 late).
- Shallow models degrade gracefully with K.

### 5.8 Revised speed/success picture (combine with RTX 3080 latency, Table A′)

Latencies here are 3080 drop-student numbers. Fused students should be ~1–2% slower than drop
(Table A, 5080), but this is not measured on the 3080.

| Point | Success (avg) | RTX 3080 chunk latency | vs teacher K = 10 |
|---|---|---|---|
| Teacher, K = 10 | 82.0 | 416.6 ms | 1.00× |
| Teacher, K = 3 | 81.5 | 178.0 ms | 2.34× faster |
| **Teacher, K = 1** | **80.0** | **107.7 ms** | **3.87× faster** |
| Best 8L at K = 10 (student early fused) | 79.75 | ~258 ms (drop early; fused not measured) | ~1.6× |
| Best 8L at K = 3 (shallow early drop) | 79.0 | 132.4 ms | 3.15× |
| Best 8L at K = 1 (shallow early drop) | 76.5 | 92.9 ms | 4.48× |

- **The teacher at K = 1 dominates every 8-layer model at K ≥ 3.** It is both faster and more
  successful.
- 8-layer models only add a point on the speed/success frontier at K = 1: ~14% faster than the
  teacher at K = 1, for −3.5 points.
- This strengthens §5.4 point 5: on LIBERO, cutting denoising steps on the full teacher is the
  better lever than depth.
- Caveat: teacher K = 1 was evaluated on the 3080, the other teacher rows on L4.

### 5.9 Results registry and model hub (infrastructure, new 2026-11-25/26)

- **All checkpoints are on the Hugging Face Hub under the org `briskVLA`**, e.g.
  `briskVLA/student_8L_early_ffn_fused`. Each has `config.json`, `run_info.json` (all args, git
  commit, GPU, params), `metrics.jsonl` and `wandb_id.txt`.
  - Code: `project/briskvla/hf_hub.py`. Training scripts auto-push `best/`.
  - `--student`, `--source`, `--policy` and `run_eval.sh` accept `org/repo[@rev]`.
- **Shared eval registry:** HF dataset `briskVLA/eval-results`, file `results.csv`, with one row per
  (model, K, episodes, n_action_steps, seed). It records per-suite success, GPU, evaluator and the
  W&B run ID.
  - Code: `project/briskvla/eval_registry.py`.
  - Subcommands: `sync-wandb`, `backfill-readme`, `record`, `check`, `plan` (coverage matrix of
    missing evals), `export-csv`.
  - `run_eval.sh` checks it and skips evals that already exist.
  - Partial runs (fewer than 4 suites) are averaged over 4 suites, so they look low. Use only
    `status=complete` rows.
  - **This is the most up-to-date source for every number in §5.5–§5.7.**
- W&B logging is mandatory in every script (`project/briskvla/wandb_log.py`). Online runs fail fast
  without credentials.
- `project/briskvla/colab_multi.sh` runs Colab jobs from several Google accounts and mounts one
  shared Drive via rclone. Colab runners: `colab_distill.py`, `colab_eval.py` (parallel lanes).
  Driver scripts and logs for the new runs are in `outputs/colab/` on the laptop (gitignored).

---

## 6. Figures

**Update 2026-11-24: figures now exist.** `project/briskvla/plots.py` (`uv run python
project/briskvla/plots.py`) writes PDF + PNG to `project/briskvla/figures/`. That folder is
gitignored, so ask the user for the files. Present now:

- `fig_method_fusion`, `fig_layouts`, `fig_student_layouts`
- `fig_distill_diagram` (plus `_paper`, `_small` variants)
- `fig_distill_main`, `fig_distill_train`, `fig_distill_val`
- `fig_zeroshot`
- `fig_latency_breakdown`, `fig_latency_vs_k`, `fig_latency_3080`
- `fig_ffn_width`, `fig_cost_relative`

They were generated before §5.5–§5.8 existed. **No figure yet shows the new fused layouts,
the shallow fused models, or the K = 1 results.** Check `plots.py` before citing what a figure contains.

Original notes on data sources for each figure:

| Figure | Data source |
|---|---|
| Held-out `chunk_mse_teacher` vs step, 3 lines | Drive `10_Research/BriskVLA/distill/{pairs,k8_fuse,k8_drop}/metrics.jsonl`, lines with `"split": "val"` (Table E) |
| Train losses vs step | same files, `"split": "train"` (keys `velocity`, `hidden`, `output`, `total`, `lr`, `grad_norm`; every 50 steps) |
| Latency stacked bars per model and K: prefix / FFN / non-FFN | `outputs/latency/fuse_vs_drop.json` → `models.<name>.steps.<K>.{prefix_ms, ffn_ms, non_ffn_ms}` (Table A) |
| FFN width vs µs | `outputs/latency/breakdown_teacher.json` → `ffn_width_sweep_us` (Table B) |
| Pareto plot: latency vs LIBERO success | Table A (latency) + Tables G/H (success) |
| Success per suite, grouped bars by model, K = 10 and K = 3 | Tables G/H, or `outputs/eval_colab/eval/*/*/eval_info.json` |
| Architecture diagram: teacher pair → fused layer (one attention, FFN_a ∥ FFN_b) | Draw from §2 |

`outputs/` is on the user's laptop and gitignored. Ask the user to upload the JSONs, or use the
numbers in this file, which are copied from them exactly.

---

## 7. What worked and what didn't

**Worked**

- The fusion construction is exact: fp32 error ≤ 1e-5 vs FFNs run in parallel, with one bf16
  rounding when stored.
- It plugs into the existing model with one config field and no forward-pass change. Merging
  already-merged students works.
- Latency: a fused k8 student gives nearly the full 2× denoising speedup of dropping
  (48.46 vs 47.82 ms at K = 10) while keeping 84.5M of 98.2M expert parameters. A width-4096 FFN
  costs 1.37× a width-2048 one, not 2×.
- Distillation: after 5000 steps, k8_fuse beats both drop baselines on held-out chunk error
  (0.1232 vs 0.1279 / 0.1280), velocity loss and hidden loss.
- LIBERO at K = 10: k8_fuse 76.3% vs its matched drop baseline k8_drop 71.3%, ahead on all 4
  suites (p ≈ 0.11, Table G).
- Colab eval: registering NVIDIA's EGL vendor json made MuJoCo render on the GPU instead of
  llvmpipe, ~10× faster rollouts (`project/briskvla/colab_eval.py`).
- Distillation infrastructure:
  - Resumable checkpoints survive Colab VM loss.
  - Three runs share one L4.
  - Teacher and student share the prefix KV cache, so the VLM runs once per batch.

- (New) Without distillation, fusion on the alternating layout: 72.0 vs 63.75 at K = 10
  (p ≈ 0.01), and 76.0 vs 71.0 at K = 3 (§5.6).
- (New) `student_8L_early_ffn_fused` is the best 8-layer model at K = 10 (79.75 vs teacher 82.0).
  It is tied with early drop, though.
- (New) Per-layer FFN widths (`expert_intermediate_sizes`) and layout-aware fusion
  (`--layout {early,spread,late,alternating,partial_fuse} --ffn fuse`) work end to end.
- (New) Infrastructure:
  - All models are on the HF Hub.
  - A shared eval registry with dedup.
  - Multi-account Colab with a shared Drive.
  - Parallel eval lanes on Colab A100.

**Didn't work, or negative results**

- (New) **Fusion is not a consistent win across layouts.** With distillation it hurts spread
  (−4.5 at K = 10). It is only noise-level better on early (+1.5). `partial_fuse` (66.8M) is not
  better than the simple layouts (§5.5).
- (New) **Distilled fused students collapse at K = 3** (early 28.0, spread 36.25) while staying fine
  at K = 1 and K = 10 (§5.5). This is unexplained.
- (New) The teacher at K = 1 (80.0%, 107.7 ms on the 3080) beats every 8-layer model at K ≥ 3 on
  both speed and success (§5.8).
- **Fusion ties the `pairs` drop layout on LIBERO** (76.3 vs 76.0 at K = 10), despite better
  chunk error.
- **Students trained for K = 10 collapse at K = 3** (−9 to −18 points) while the teacher stays at
  ~82%. Fusion gives no robustness to fewer steps (fuse 62.5 vs drop 62.0 at K = 3).

- **Fusion without training is not better than dropping** (Table D). The parallel-FFN
  approximation is not accurate in this 720-wide, 16-layer expert. `pairs` (dropping every other
  pair of depths) is the best starting point.
- `torch.compile` on the teacher gave no meaningful speedup (~3%, within noise).
- FFNs are only ~10% of expert time, so fusion can't reduce latency by itself: it only lets depth
  reduction keep more parameters. The speedup comes from depth.
- Upstream SmolVLA's own `num_expert_layers` option is broken for k = 8. It gives cross-attention
  shapes to layers that run joint attention and crashes on the first forward pass. We replaced it
  with `expert_vlm_layers`; the details are in `project/briskvla/README.md`.
- Ops issues on Colab, solved:
  - Colab Pro sessions time out when idle.
  - `colab ssh` allows only one connection at a time.
  - Keeping a client attached to `colab exec` and polling with one-shot ssh works.

---

## 8. Open TODOs

1. ~~Finish the 3 runs~~: done 2026-11-20 16:17 EST (Table E).
2. ~~LIBERO success on Colab~~: done (Tables G/H). Optional: more episodes or eval seeds for
   k8_fuse vs k8_drop to make the 5-point K = 10 gap significant. Compare settings with Benny's
   eval (§5.4).
3. **Final latency on the RTX 3080** (Tailscale host `devansh`; shared with teammates, so check
   `tmux ls` / `nvidia-smi` first).
   - **Partly done:** teacher and the spread/early/late drop students (Table A′, §5.1).
   - **Still missing:** every FFN-fused model. Use `latency.py --policy name=briskVLA/<repo>`, with
     the same clock lock and settings as `rtx3080_locked.json`, and `--breakdown` for FFN time.
   - Until then, label the 5080 tables as RTX 5080.
3b. (New) **Investigate the K = 3 collapse of distilled students** (§5.5, point 3).
   - First, re-run one K = 3 eval of `student_8L_early_ffn_fused` on another GPU, and diff
     `run_metadata.json` against its K = 1 run.
   - Then check whether it tracks the output loss: compare with Shallow-π (no output loss) at K = 3.
3c. (New) Same-hardware re-evals. The success rows now come from L4, A100, 3080 and 5070 GPUs
   (§1). If time allows, re-run the headline comparisons on one GPU type:
   - early fused vs drop;
   - shallow alternating fused vs drop;
   - teacher at K = 1.
3d. (New) Fill the Shallow-π spatial-suite gap in the registry, so those rows have 4 suites.
4. **Fewer denoising steps:** distill with `--student_num_steps 3` so the student is trained for
   K = 3, and compare with running a K = 10-trained student at K = 3.
5. **Ablations on other branches, planned and not started.** Full plan in
   `/home/devansh/.claude/plans/create-a-plan-with-stateful-riddle.md` on the user's laptop.
   - `devansh/attn-fusion`: also run both attentions of a pair in parallel. That keeps all 98.2M
     parameters at depth 8, an upper-bound reference.
   - `devansh/prune`: prune the fused FFN width with neuron score mean|silu(gate)·up| × ‖down col‖.
     Prune to 2048 for a same-size comparison with drop (49.1M), or to 3072 / 4096.
   - `devansh/iterative-fusion`: a round driver for compress → distill rounds, and a 2×2 experiment
     at final depth 4 with equal total distill steps: {drop, fuse+prune} × {one-shot 16→4,
     iterative 16→8→4}. Hypothesis: iterative fuse is best.
6. `keep` ablation (first / last / alternate) after training, not just zero-shot.
7. More seeds, at least for k8_fuse vs k8_drop, to put error bars on Table E.

---

## 9. Uncertain or caveats (state these honestly in the report)

- **Single seed, no error bars.** Validation uses 200 held-out chunks with fixed noise. The run-to-run
  spread is unknown. The final gap between fuse and drop (0.1232 vs 0.1279 best, 0.1254 vs 0.1298
  at step 5000) may be within noise.
  Validation curves are non-monotonic: pairs rose from 0.1905 to 0.2246 between steps 1000 and 1500.
- **Offline metric ≠ task success.** `chunk_mse_teacher` is a proxy; LIBERO success may rank the
  models differently.
- **Latency is from the RTX 5080, not the final RTX 3080.** The relative ordering should hold, but
  the absolute numbers, and how much a wider FFN costs, may change on the older GPU.
- **Not a same-size comparison yet.** k8_fuse has 72% more expert parameters (and 61% more FLOP
  per step) than k8_drop at about the same latency. If fuse wins, part of the credit is capacity.
  The pruning branch (width 2048) is the same-size control.
- Zero-shot (Table D) and main-run (Table E) step-0 numbers use different held-out sets (15 vs 85
  episodes), so don't compare them directly. The 0.584 vs 0.337 gap for pairs comes from the
  different episodes, not a bug.
- With `hidden_map uniform`, the `pairs` student is matched to teacher depths 1,3,5,…,15, not to
  the layers it was copied from. That is a design choice that may affect pairs.
- Wall-clock: the three runs share one L4, so `s_per_step` in `metrics.jsonl` is not a clean
  training-cost number.
- The `final` line of each `metrics.jsonl` will include a median `sample_actions` latency measured
  on the Colab L4 while other runs share the GPU. **Don't report it as latency.**
- LIBERO success: 100 episodes per suite gives ±8–9 points per suite and ±4–4.5 per average. The
  k8_fuse vs k8_drop gap at K = 10 (76.3 vs 71.3) is p ≈ 0.11. At K = 3, students were not
  trained for 3 steps.
- Success at the per-suite level can reverse the offline metric: pairs is worse than fuse on
  `chunk_mse_teacher` but ties it on success.
- (New) **Mixed eval hardware.** Success rows in §5.5–§5.7 come from Colab L4, Colab A100, the
  RTX 3080 laptop and an RTX 5070 laptop. One 5070 run used CPU rendering at batch 2. Settings are
  otherwise identical. But a fused-vs-drop pair is often evaluated on different GPUs, e.g. early
  fused on A100 and early drop on L4. The GPU is listed in every table. Mention this in the report.
- (New) **`hidden_map` differs between experiments:**
  - §5.3/§5.4 (alternating, `pairs`) used `uniform`.
  - §5.5 and §5.7 used `same_depth`.
  - So `student_8L_spread` exists twice: 76.0 with `uniform` and 77.8 with `same_depth`, both at
    K = 10. These are different models, so don't mix them in one comparison.
- (New) Pooled 300-episode rows (†, §5.7) re-run init states 0–9, so they are not 300 independent
  episodes.
- (New) `best/` checkpoints of shallow models are still chosen by `chunk_mse_teacher`, a teacher
  metric, even though their training never sees the teacher.
- (New) The `early` fusion pairing moves FFNs away from their original depth: depth 7 gets
  teacher FFNs 14 and 15. It is a design choice, not the "consecutive pairs" construction of §2.
  The residual-stream argument of §2 does not directly justify it.

---

## 10. Related work to cite (with what we checked)

- **SmolVLA:** Shukor et al. 2025, arXiv 2506.01844. The base model.
- **FFN Fusion:** "Rethinking Sequential Computation in Large Language Models", Bercovich et al.
  (NVIDIA), arXiv 2503.18908. Fuses runs of consecutive FFNs into parallel wide FFNs in LLMs, after
  removing attention. Closest prior method; it is LLM-only.
- **Shallow-π:** arXiv 2601.20262. Distills a VLA's action head into fewer layers. Closest to our
  drop baseline; must be cited and distinguished: we merge instead of dropping.
- **Other VLA efficiency work found in our search:**
  - CLP (arXiv 2606.20246)
  - DySL-VLA (dynamic layer skipping)
  - AdaVLA (adaptive compute)
  - an XPU characterization paper reporting that the VLA action expert is memory-bound at batch 1,
    consistent with our Table B
- Our search found **no prior work applying parallel-layer or FFN fusion to a VLA or a
  flow-matching or diffusion action head**. Check these IDs and titles before citing. The ones not
  given with an arXiv ID above must be looked up.
- Background: flow matching (Lipman et al. 2023); LIBERO (Liu et al. 2023); knowledge distillation
  (Hinton et al. 2015).
