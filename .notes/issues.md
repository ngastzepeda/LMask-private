# Issues in LMask (TSPTW)

Links point to lines on branch `lmask_depot_return`.
"Authors" = original LMask code (HaijunZou-sms, initial commit 3c5b6c0, 2025-09-30).
All fixed issues need the retraining (v2). Fix sites carry a short `# Note:` comment.

## 1. Depot return never time-checked (authors) - FIXED
- Late return counted as feasible, mask never checked it. reply.tex:33 claims it was enforced.
- Effect (AMAI re-check 2026-12-14): feasible n20 993->966, n50 955->945, n100 unchanged.
- Fix: [env.py:197-203](../lmask/envs/tsptw/env.py#L197-L203) (penalty + feasibility),
  mask step 2 [env.py:61-73](../lmask/envs/tsptw/env.py#L61-L73).

## 2. Service time counted twice in lookahead mask (authors) - FIXED
- `current_time` is the departure time, mask added service(cur) again -> mask too strict.
- Fix: [env.py:48](../lmask/envs/tsptw/env.py#L48) (step 2), [env.py:82](../lmask/envs/tsptw/env.py#L82) (step 3).

## 3. Model did not see service times (authors) - FIXED (v2 runs)
- Why it was left out: all of LMask's own data has service time 0 (generator, generate_datasets.py,
  Dumas benchmark), so the feature would be constant; "temporarily" = until data with service
  times. AMAI data has them (n20 up to 30), and AMAI's own TSPTW models use them.
- Fix: `use_service_time` [env_embeddings.py:95-120](../lmask/models/env_embeddings.py#L95-L120) (authors' lines kept),
  `true` in all 8 [configs/experiment/feasible/](../configs/experiment/feasible/) yamls. The flag
  exists only so the old 4-feature checkpoints still load. Deviation from the published LMask
  architecture -> mention in the paper.

## 4. Lookahead steps 1 and 3: no depot check in the mask (authors) - FIXED
- Not used for our results. [env.py:32](../lmask/envs/tsptw/env.py#L32), [env.py:93](../lmask/envs/tsptw/env.py#L93).

## 5. TSPTWLazyMaskEnv (authors) - FIXED
- Not used for our results (only `driver/test_dumas.py`). Duration without service time
  [env.py:327](../lmask/envs/tsptw/env.py#L327); violations at departure time, no depot return
  [env.py:370-383](../lmask/envs/tsptw/env.py#L370-L383).

## 6. Retraining infrastructure - DONE
- Run names `_v2_s<seed>` [start_job.sh:58-70](../start_job.sh#L58-L70); gather defaults
  [gather_checkpoints.sh:34-35](../gather_checkpoints.sh#L34-L35); resume only v2
  [resume_jobs.py:162-163](../resume_jobs.py#L162-L163); eval scripts `--ckpt_dir`, v2 names
  ([ckpt_names.py](../lmask/utils/ckpt_names.py)), results to `*_v2/`.

## 7. Best-checkpoint selection - DONE (both kept)
- Verified by two independent agents (code + GitHub optsuite/LMask = HaijunZou-sms/LMask):
  - LMask authors: easy/medium monitor `val/max_aug_reward`, hard `val/ins_feas_rate` (by
    hardness, not size; no n20 configs). All runs save_top_k -1 (every 5 epochs), checkpoints
    picked by hand into `selected_checkpoints/` -> which one they reported is unknown. Paper
    (arXiv v1 2025-05-23, v2 2026-04-03, ICLR 2026) says nothing about checkpoint selection.
    Config update 2026-02-01 (n100-hard -> ins_feas_rate, n100 bs 64/lr 1e-4) = after v1 and the
    repo release (2025-09-30), before v2; Table 5 of v2 matches it.
  - Upstream PIP: no feasibility-first rule; POMO val-best = feasible-only cost, AM no val-best;
    released checkpoints are last epochs. The feasibility-first tie-break is our own change.
  - `max_aug_reward`: no penalty, infeasible instances dropped. Lightning keeps the earliest
    epoch on ties (ins_feas_rate ties often).
- Decision (2026-12-27): keep both in one run: `best.ckpt` (max_aug_reward, = paper runs, authors'
  medium rule, reported as main result) and `best_feas.ckpt` (ins_feas_rate, authors' hard rule),
  compare afterwards. Second callback in all 8 configs; gather picks `best_feas` by its own score
  ([gather_checkpoints.py](../gather_checkpoints.py)); eval scripts `--modes best best_feas`.
- Resume: Lightning restores best scores only if the checkpoint dir is unchanged (new timestamp
  dir per attempt), so each attempt tracks its own best; gather compares across attempts and now
  keeps the earliest on ties.

## Later (outside this repo)
- AMAI `source/latex/build_tables.py` and `build_benchmark_tables.py` read `lmask_best` /
  `amai_best` -> `TODO(lmask-v2)` added there (2026-12-27); paper D5 todo (l. 860) extended.
- Paper runs used configs/experiment/feasible/lmask/*_amai.yaml ("LMask") and
  feasible/amai/*_amai.yaml ("LMask (adj.)"); settings in the 8 checkpoints = current configs.
- Paper l. 864: batch 64 at n=100 is also the authors' own n=100 setting (configs/experiment/main);
  `train_data_size` in the configs is unused (the fixed 100k train file is used).
- `baselines/ortools_baseline.py:35`: authors' TSPDL TODO, not ours.
