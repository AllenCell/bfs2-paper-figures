# PR #777 update — PROGRESS (update after every step)

Task: put validated exp/combined-r6 @ 175cfb187 onto PR #777 (feat/ctc-benchmark, was 3fb1fb674b84dc724c1dc9275affd832a892bebc),
built on rebased #780 (origin/fix/tracking-bead-debris-followup 8c8685f85). Worktree /home/derekt/bfs_wt/pr777, branch pr777/rebuild (local name).
User approved force-push. Do NOT merge. No git stash, no pkill -f.

## Log
- 2026-09-29: started. origin/main 5aadedc9c, #777 3fb1fb674, #780 8c8685f85.
- STEP 1 DONE. Verified: `git log 23abf21e..origin/main -- bfs2/tracking scripts/benchmark_ctc_tracking.py` empty (main's only
  tests/test_tracking change is #787's USE_GPU autouse fixture). Range 57861294..175cfb187 = 91 commits: all 12 #777 harness commits
  (patch-id match 12/12), 0 of #780's (patch-id + subject overlap 0). Worktree /home/derekt/bfs_wt/pr777, local branch
  feat/ctc-benchmark-combined (upstream unset), on origin/fix/tracking-bead-debris-followup 8c8685f85; cherry-picked all 91.
  One conflict: pyproject.toml [tool.setuptools.package-data] (main added recipe_library, 37ada18f6 added "bfs2.tracking" models/*.json) -> kept both.
  Reworded the one non-conventional header (8270ebeae "exp: ...") -> "fix(tracking): detach rejected daughters, pick the split parent
  the daughters centre on, gate sister sizes" via filter-branch --msg-filter (tree unchanged; refs/original deleted).
  HEAD 8592542806bdd94c44d7d1b81e8bd24f7a6353a4. `git diff 175cfb187 HEAD -- bfs2/tracking scripts/benchmark_ctc_tracking.py` EMPTY;
  tests/test_tracking diff = exactly main's #787 change (test_nucleus_tracker.py, test_remediation_1a.py). Whole tree = 3-way merge
  (base 23abf21e) of origin/main + 175cfb187 except the 2 conflicted files: pyproject (both kept) and test_denoise_cp3_runner.py (= #780's rebased version).
- STEP 2 DONE. Default path: track_link_model=default -> bfs2/tracking/models/tracking_scorer.json via Path(__file__) (tracked, 121 KB,
  no path strings inside); pyproject package-data "bfs2.tracking" = ["models/*.json"] ships it. New params track_appearance_weight (0.03),
  track_link_model (default), track_intensity_image_folder ("") are in DEFAULT_PARAMS, processing_parameters.csv, TrackingRequest,
  params_adapter (TrackingParameters/BFS2Configuration does not mirror recent track_* params — they are CSV-level by convention, see
  default_configs.py:55). track_use_features removed everywhere (only a test asserting its absence remains). Absolute paths: only a
  /mnt/f path in scripts/train_tracking_scorer.py docstring -> fixed. Guide lacked track_link_model row -> added (guide as a whole is
  stale on main too; not regenerated to keep the diff focused; gen_param_docs --check is not in CI).
  Commit b8f95a01f (docs(tracking): list track_link_model ... drop a workstation path).
- STEP 3 (in progress): ruff check bfs2 clean; ruff check on every test/script file #777 touches clean (the 49 `ruff check tests/`
  errors are in untouched files, pre-existing; CI lints bfs2 only); ruff format --check bfs2 clean (322 files) + touched tests clean;
  mypy bfs2 --ignore-missing-imports --no-strict-optional: Success (322 files); sync_deps --check --skip-locks OK; notices OK; LF only.
  Full suite run 1 (CUDA_VISIBLE_DEVICES=0): 6 failed / 13029 passed: 4 omezarr_hardening + 1 test_adapters gpu_devices = artifacts
  of hiding GPU 1 (pass with both visible); 1 REAL: tests/test_api/test_api.py::TestRunTracking::test_run_tracking_with_request —
  mock returned bare Paths, run_tracking now unpacks (path, tp) for _intensity_images_for. Fixed the mock to the real shape:
  commit ab6789479. Full suite rerun -> logs/pytest_full2.log. pandas-3 venv: scratchpad civenv (requirements-ci.txt, pandas 3.0.6).
- STEP 3 DONE. Full suite (both GPUs visible, conda env pandas 2.3.3) `-m "not slow and not gpu" -n 8`: 13035 passed, 11 skipped
  (logs/pytest_full2.log). CI-equivalent under CI pins (scratch venv requirements-ci+dev, pandas 3.0.6, numpy 2.5.3, markers
  "not slow and not gpu and not requires_cellpose and not gui", --dist loadfile): 12687 passed, 179 skipped, 0 failed
  (logs/pytest_ci_pandas3.log). GPU tests on GPU 0 per file: 2+7+2+1+5 = 17 passed (logs/pytest_gpu.log).
  Windows scan of added lines: text I/O in new tests is ASCII; ctc_export writes utf-8 with newline="\n". No CRLF.
- STEP 4 started 11:00: work/pr777/smoke.sh (PID 4176253) -> exp/pr777_smoke, log work/pr777/smoke.out (done = SMOKE_DONE)
- STEP 5 started 11:01: coderabbit usage 5/5; review --committed --base origin/main (70 files incl. #780's) -> logs/coderabbit.out
- STEP 5: CodeRabbit CLI done: 6 findings (2 major, 4 minor), full text logs/coderabbit.out. Triaging.
- STEP 4 DONE (pre-CodeRabbit-fix tree 8592542/b8f95a0/ab67894, tracker code == 175cfb187): smoke CE 01, PSC 01, HSC 02 on GPU 0
  with LODO models (exp/r5_model/lodo) -> exp/pr777_smoke: res_track.txt, every mask and every score column IDENTICAL to
  exp/combined_r6 (work/pr777/same_ctc.py: ALL_IDENTICAL). CLB CE01 0.9646, PSC01 0.9222, HSC02 0.9651.
- STEP 5 triage: #1 test_false_division.py:96 and #6 mitosis_detection.py:2162 are #780's code (40a7d16b8/d054ef91e, test file
  not in #777) -> not changed here, report for #780. #3 local-flow dense assignment (perf, O(n^3)) -> declined for this PR
  (changes outputs; measured TRIF 2347 s / 15.9 GB is the largest case); follow-up. #5 handoff doc step 3 stale -> fix.
  #2 reshape same-size-different-shape images -> fix (no-op when shapes match, as on all benchmark data).
  #4 REAL BUG, CONFIRMED ON THE VALIDATED LATTICE OUTPUT: corrections (written label -> current track) already contain every
  deferred bead/rejoin move; composing both double-applies chains: handoff {1:7,2:1} o {1:7,2:1} = {1:7,2:7}.
  exp/combined_r6_lattice tracked masks: track 96 (the T232 handoff) has NO pixels at T232-236 though tracking_data.json lists
  it (checker scratchpad check_masks.py). tracking_data.json (what the truth check reads) is unaffected. Fix: clear pending
  before deferring the corrections. Plan: rerun full LODO tracking (38 seqs) + lattice after the fixes, compare outputs.
- STEP 5 fixes committed: cb7b0f4e4 fix(tracking) handoff relabel applied twice (orchestrator: pending_relabels.clear() before
  deferring corrections; new test test_output_options.py::test_a_bead_handoff_gives_the_nucleus_and_the_bead_their_own_written_labels,
  FAILS on the unfixed code: (3,3) != (1,3)); 2b827ac11 fix(tracking) reshape only across singleton axes (+ parametrized test in
  test_appearance_term.py; refused case fails on old condition); 96dde40f8 docs handoff step 3.
  Verification running: work/pr777/track_all.sh (38 LODO seqs, GPU 0, PAR 2, tracking only, then same_ctc.py vs combined_r6)
  -> exp/pr777_lodo, log work/pr777/track_all.out (TRACK_ALL_DONE). Lattice: work/combined/lat.sh pr777 tree -> exp/pr777_lattice
  on GPU 1, log work/pr777/lat.out (LAT_DONE). Another session's HOCT job (pid 228868) shares both GPUs: timings not clean.
- After fixes (HEAD 96dde40f8): ruff bfs2 + touched tests clean, format clean, mypy Success (322); full suite 13038 passed / 11 skipped
  (logs/pytest_full3.log); pandas 3.0.6 CI-equivalent 12690 passed / 179 skipped (logs/pytest_ci_pandas3_2.log); GPU 17 passed
  (logs/pytest_gpu2.log).
- PR body draft: work/pr777/pr_body.md (placeholders VERIFICATION/PYTEST_* to fill). Title planned:
  "feat(tracking): CTC root-cause fixes, learned division veto and memory cuts with BFS vs HOCT benchmark".
  Guard script check_messages(title, 115 commit msgs + body): no violations; no "breaking" wording in body.
  NOTE: test.yml runs on pull_request only for base main/develop. Plan: push with base=main, let Tests run on the new head,
  then retarget base to fix/tracking-bead-debris-followup; later pushes need `gh workflow run test.yml --ref feat/ctc-benchmark`.
- Coordinator: new commits end with Co-Authored-By + Claude-Session: https://claude.ai/code/session_01Km9i2A9wgX3NaHwzfcLPuR; PR body ends with Generated line + blank + session URL (applied to pr_body.md). Existing commits not rewritten.
- VERIFICATION DONE (HEAD 96dde40f8, after CodeRabbit fixes):
  * CTC: all 38 LODO sequences re-tracked (exp/pr777_lodo, no FAIL): res_track.txt and EVERY mask identical to exp/combined_r6
    (same_ctc.py ALL_IDENTICAL) -> all CTC scores unchanged, no rescoring needed.
  * Lattice (exp/pr777_lattice, GPU 1): truth 52/52, 0/13, 17/17, 6 cont, 372 tracks, 106 div = reference; tracking_data.json,
    fiducials.csv, object_id_to_track_id.csv, tracking_statistics.csv, frame_statistics.csv IDENTICAL to combined_r6_lattice.
    Tracked masks differ ONLY at T232-T236, voxels 507 -> 96 (the handoff nucleus now carries its own track id); mask/JSON
    consistency check: 0 listed tracks without pixels (was track 96 at T232-236). Timing 3383 s NOT valid (another session's
    HOCT held GPU 1, load ~14).
- STEP 6 DONE 12:47: pushed 96dde40f8aedabc74df395177074455c30c81aec to feat/ctc-benchmark (force-with-lease on 3fb1fb674b84...). 96 commits on #780 head.
- STEP 7a: title+body set via REST PATCH (gh pr edit fails: token lacks read:org for GraphQL). Base still main so Tests run on the new head; retarget after CI.
- STEP 8: CI running on 96dde40f8 (Tests run 36621735793, Conda Solve 36621735994). Lint pass, No Major Bump pass, CodeRabbit 'Review paused' (auto-pause; not re-requested).
- STEP 8 DONE: all checks green on 96dde40f8 with base main (Tests run 36621735793: Lint, Dependency Audit, Docs Build,
  Test (Linux) 4m27s, Test (Windows) 3m29s, All Checks Passed; codecov patch+project pass; Conda Solve 4 dry-runs pass;
  No Major Bump pass). GPU Tests / sync / claude skipped by design.
- STEP 7b DONE 12:53: base retargeted main -> fix/tracking-bead-debris-followup via
  `gh api -X PATCH repos/derekthirstrup/BFS/pulls/777 -f base=fix/tracking-bead-debris-followup` (after CI, because test.yml's
  pull_request trigger only fires for base main/develop). PR now 96 commits / 58 files; mergeable, state clean;
  "Refuse breaking-change markers" re-ran on the edit: pass. CodeRabbit: "Review paused" (auto_pause_after_reviewed_commits),
  summary comment not rate-limited; last genuine GitHub review was on 20a88536 (2026-09-25); NOT re-requested per instructions.
  Later pushes while base != main: Tests only via `gh workflow run test.yml --ref feat/ctc-benchmark`.
  When #780 merges (branch deleted) GitHub retargets #777 to main; if the branch is kept, set base back to main by hand.
- NOT MERGED. TASK COMPLETE.
- check_masks.py (tracked masks vs tracking_data.json) copied to work/pr777/.
