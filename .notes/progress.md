# Progress

Background: AMAI2025 `.notes/vehicle_cost_fix.md` l. 533-583 (neural re-check 2026-12-05,
LMask exact re-check 2026-12-14). Session there: beb8b29a-8c1d-4df2-bddf-e287fc48d2c6.
Issues and code links: issues.md.

## 2026-12-14 (AMAI2025 session)
- Found issue 1. Commits on `lmask_depot_return` (local only): 663df14, af6b801 (fix),
  2b08fd1 + 164436a (v2 run names, checkpoints_v2).

## 2026-12-22
- Reviewed af6b801: correct. Found issue 2 (authors' bug, git blame 3c5b6c0).

## 2026-12-27
- User: implement all TODOs, remove dead comments, no review needed this session.
- Fixed issues 2-6 (see issues.md); TODO/CHECK comments replaced by short permanent comments;
  removed commented-out code (model.py, base.py, local_search.py) and the unused grad_norm import.
- Files with CRLF line endings (most of lmask/, configs, start_job.sh): keep them when editing.
- Verification (scripts in the session scratchpad, not in the repo):
  - Brute force (6 customers, random windows, service times, tight depot deadline, 2 seeds,
    ~6700 tours): masks of lookahead 1/2/3 never block a feasible tour; TSPTWEnv and the lazy
    env's feasibility = exact checker on every tour.
  - Old checkpoints with the fixed env, all tours re-scored by an independent numpy checker on the
    raw data: 0 mismatches. Feasible lmask n20 971, lmask n50 980, amai n100_sw 982 (/1000);
    the fixed mask alone already helps (old ckpts, no retraining).
  - Training smoke run (n20, 3 batches, use_service_time) OK, checkpoint has 5 node features.
  - All 3 eval scripts run with --ckpt_dir on an old (4 features) and a v2-named (5 features)
    checkpoint; resume --only filter tested.

- Later the same day: comments cut to one or two `# Note:` lines per fix site (user wants few
  comments); checked the paper (learning2solve.tex l. 860-864, reply.tex:33): configs match the
  described runs; open: checkpoint selection (issue 7). Tests re-run, all pass.

- Restored the authors' comments I had removed (model.py, base.py, local_search.py, embedding);
  embedding change redone on top of the original lines. Added TODO(lmask-v2) in AMAI table
  scripts and extended the paper's D5 todo. Tests re-run, all pass.

- Issue 7 decided: two best checkpoints per run (best, best_feas). Verified by 2 independent
  agents. End-to-end test (train, resume, gather, eval both) OK. Seed plan corrected: one seed.
  Note: with 16-mixed the first optimizer steps are skipped (grad scaler), normal.

## Next
- [ ] User commits (buckets in chat).
- [ ] Push branch, retrain v2 on winf4gpu, one seed (multiple seeds only for AMAI's own main
  runs): `./submit_jobs.sh` (default seed 33609).
- [ ] Gather (`bash gather_checkpoints.sh`), evaluate with `--ckpt_dir checkpoints_v2 --modes best best_feas`.
- [ ] Paper: depot return now enforced for LMask too (reply.tex:33); mention service-time feature.
