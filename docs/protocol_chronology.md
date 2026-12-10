# Protocol chronology (evidence check, Phase 10 revision, 2026-12-10)

Every timestamp below was read from existing evidence: the Git history, the two one-line audit logs, file
modification times under `data/external/georgia/` (git-ignored) and the public GitHub releases API. No
timestamp was typed from memory. Local time is IST (UTC+5:30).

## Fold 10 (PTB-XL), internally pre-specified

| Event | Local time (IST) | Evidence |
|---|---|---|
| Analysis plan `src/evaluation/phase6_plan.py` first committed | 2026-12-08 15:13:13 | commit `eec3e74` |
| Plan approved (decision-log sign-off) | 2026-12-08 15:52:23 | commit `94a5d69` |
| Single audited Fold-10 unlock (51 runs) | 2026-12-08 15:52:49 | `logs/test_unlock_audit.log` = `docs/test_unlock_audit_record.txt` |

The plan was committed 39 minutes before the unlock. It was not deposited in an external registry.

## Georgia G12EC (external protocol, publicly timestamped)

| Event | Local time (IST) | UTC | Evidence |
|---|---|---|---|
| Protocol lock committed | 2026-12-09 13:08:16 | 07:38:16 | commit `a9d802c` |
| Annotated tag `d64-protocol-lock` created | 2026-12-09 17:31:31 | 12:01:31 | tag object `1264ca2` -> `a9d802c` |
| `a9d802c` pushed to `origin/main` | 2026-12-09 17:31:12 | 12:01:12 | remote-tracking reflog |
| GitHub release published | 2026-12-09 17:38:16 | 12:08:16 | GitHub API `published_at` 2026-12-09T12:08:16Z |
| First Georgia file written | 2026-12-09 17:46:11 | 12:16:11 | file mtimes under `data/external/georgia/` |
| Last Georgia file written | 2026-12-09 19:23:18 | 13:53:18 | file mtimes |
| Single audited Georgia evaluation | 2026-12-09 19:29:39 | 13:59:39 | `logs/external_eval_audit.log` = `docs/external_eval_audit_record.txt` |

The release was public 8 minutes before the first Georgia file was written. The audited run used commit
`a9d802c`, the tagged commit.

## Analyses added after an unlock (all exploratory)

- Fold 10: the post hoc threshold-transfer and recalibration checks (`experiments/phase7_posthoc_check.py`).
- Georgia: MI Clopper-Pearson intervals and MI-excluded sensitivity (`experiments/phase10_mi_posthoc.py`,
  2026-12-10), computed from the stored predictions only.
