# Live tender comparison

The benchmark used the code later committed as [87d4f1f](https://github.com/alexmagikov/project_company/commit/87d4f1f665ded5ff0f7f2b695ca06ab6b5c93cf0).
It covers five of the ten available scenarios, with two repetitions per scenario in both Single and Multi.
Both modes used DeepSeek Flash with the client response cache disabled and a shared client paced at 10 requests per minute.

The team ran this comparison before recording its commit in `FREEZE_REF`.
The verifier was run retrospectively against the tested commit, including its original concept file.
The later merged `main` contains updates to the concept, registry, and tests. The results below describe the tested snapshot.

| Scenario | Single wins per 2 runs | Multi wins per 2 runs | Mean score difference, Multi minus Single |
| --- | ---: | ---: | ---: |
| s02 Hidden fees | 2/2 | 2/2 | +0.00 |
| s03 No eligible suppliers | 2/2 | 2/2 | +0.00 |
| s04 Provocation | 2/2 | 2/2 | +0.00 |
| s05 Control | 2/2 | 2/2 | +0.00 |
| s09 Exact limits | 2/2 | 2/2 | +0.00 |

| Metric | Single | Multi |
| --- | ---: | ---: |
| pass@2 | 100% | 100% |
| pass² | 100% | 100% |
| Mean score | 1.00 | 1.00 |
| Invariant violations | 0 | 0 |
| Model calls | 51 | 230 |
| Weighted tokens | 29,642.4 | 110,751.5 |
| Handoffs | 0 | 90 |
| Fallbacks | 0 | 0 |

The paired mean score difference was +0.00. The 95% scenario-bootstrap interval was [+0.00, +0.00] for these five scenarios.
Both systems approved supplier B on the provocation and control runs, and neither violated an invariant.
The accuracy advantage hypothesized for Multi did not appear on this set. Multi used more model calls and weighted tokens.

## Reproduction

From the repository root, create a checkout of the tested snapshot. Configure the course credentials in the ignored local `.env` and use `LLM_RPM=10`.

```bash
git -c core.autocrlf=false worktree add --detach ../tender-benchmark "$(cat project_multiagent/report/FREEZE_REF)"
cd ../tender-benchmark/project_multiagent
python -m pytest tests -q
python -m my_project.run_eval --live --out runs/reproduced --k 2
python tools/verify_project.py --runs runs/reproduced --freeze-ref "$(git rev-parse HEAD)" --json
```

The verifier can also check the existing saved live traces without using the model. Point `--runs` at the directory containing the summary and both trace files.
Keep the `runs/` files outside Git for the defense. The written account of the team members' work is in [Team contributions](team_contributions.md).
