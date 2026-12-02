# Agentic-RAN deterministic-first focused study

## Purpose

Independent follow-up to the 17-controller PA-SPI campaign. This study tests five controllers in the original six synthetic environments, under new common-random-number test seeds. It reuses the 20 frozen PA-SPI models rather than retraining them. It is not a native 5G NR or physical hardware experiment.

## Installation

1. Update your existing `vtavakkoli/Agentic-RAN` checkout (`git pull --ff-only origin main`). The runner and PowerShell wrapper are included in the repository under `scripts/`.
2. If not already extracted, put `paspi-confirmatory.zip` into the repository directory and extract it under `results/`, producing `results/paspi-confirmatory/protocol_frozen.json`, `artifact_sha256.json`, and `training_run_00` through `training_run_19`. Use only your own trusted joblib files; loading untrusted pickles can execute code.
3. Reuse the existing `ran-gym-campaign-test` image from the original experiment. The model archive records scikit-learn 1.9.1; the script fails on incompatible scikit-learn versions. If the original image is gone, rebuild with the original dependency versions rather than silently loading the models in an incompatible environment.

## Windows PowerShell

From the repository root:

```powershell
# If not already extracted:
Expand-Archive .\paspi-confirmatory.zip -DestinationPath .\results

# Small end-to-end test (240 evaluation episodes, 7,680 steps):
powershell -ExecutionPolicy Bypass -File .\scripts\run_deterministic_focus.ps1 -Smoke -Workers 1

# Full focused study (60,000 evaluation episodes, 1,920,000 steps):
powershell -ExecutionPolicy Bypass -File .\scripts\run_deterministic_focus.ps1 -Workers 4
```

The wrapper logs Docker engine and Compose metadata separately. Use `-Workers 1` for less concurrent CPU contention when decision-time measurements are central. Parallel and serial results should not be pooled for latency estimation. Output names include a UTC timestamp and cannot overwrite earlier evidence. You may set `-Source 'other-run/confirmatory'` for a different directory within `results/` containing the same complete archived protocol.

## Direct Docker Compose command

```powershell
docker compose -f docker-compose.ran-gym.yml run --rm --pull never `
    --entrypoint python `
    -v "${PWD}/scripts/research_deterministic_focus.py:/workspace/research_deterministic_focus.py:ro" `
    ran-gym-campaign-test /workspace/research_deterministic_focus.py `
    --source /workspace/results/paspi-confirmatory `
    --output /workspace/results/deterministic-focus-v1 `
    --workers 4
```

For smoke testing, add `--smoke` and change the output directory to `deterministic-focus-smoke-v1`.

## Protocol

- Methods: existing PULSE, existing frozen PA-SPI, unweighted MaxWeight, Lyapunov drift-plus-penalty (DPP), existing channel/queue greedy. All operate on the same state and five actions.
- MaxWeight: maximize `sum(q_i * mu_i(a))`, using nominal offered service. No test tuning.
- DPP: minimize a quadratic queue-drift upper bound plus V times the original nominal violation, switching and allocation penalty. Choose among three queue-weight vectors and six V values using 24 fresh validation episodes per block (18 configurations, 8,640 validation rollouts across 20 blocks). No access to shifted dynamics coefficients or future shocks. This is a finite-action toy adaptation, not a proof of queue stability for NR.
- Test: 20 blocks, each corresponding to one archived PA-SPI training run, 100 new seeds per block, 6 scenarios, 32 steps, 5 policies. Deterministic controllers do not undergo 20 training runs. Fresh seed families are disjoint from the original campaign. Every policy receives the same initial conditions and exogenous seed for each paired episode. No held-out adaptation; negative findings are retained.
- Outcomes: mean cumulative reward, aggregate and per-slice queue-violation proxy, switching, violation streaks, lower fifth percentile, CVaR05, mean episode-level p50/p95/p99 decision latency.
- Inference: paired block-level bootstrap (20,000 draws), two-sided sign-randomization (100,000 draws), Holm adjustment across seven predeclared contrasts. Per-slice risk differences use descriptive 95% intervals and a 1 percentage point margin; no simultaneous safety certification.
- Timing: uses the original evaluator's host policy-call timing; includes state copy, excludes network and physical scheduler latency. Policy ordering rotates. One warm-up episode per policy/block is excluded from evaluation. Concurrent workers can affect latency.

## Outputs

`protocol_frozen.json`, `environment.json`, `rankings.csv`, `scenario_means.csv`, `block_means.csv`, `summary.json`, `artifact_sha256.json`, and per-block `selection.json`, `episodes.csv.gz`, `steps.csv.gz`. Includes model hashes, validation scores, seed rules, action receipts, version and CPU metadata, and all comparisons regardless of which controller wins.

## Local verification performed when preparing this patch

Python syntax check; original protocol and all 20 model and 20 frozen-selection hashes verified against the supplied archive; seed-disjointness check; 1,000 randomized-state tests of MaxWeight and Lyapunov bound/valid action; statistics test on 240 fabricated fixture rows (not experiment outcomes). The local tests used the repository's fetched action constants and a minimal import shim because Docker and Gymnasium are absent in the authoring environment and the local scikit-learn version is incompatible with the archived models. No end-to-end simulator smoke or full run was executed here. Run the provided Docker smoke first.
