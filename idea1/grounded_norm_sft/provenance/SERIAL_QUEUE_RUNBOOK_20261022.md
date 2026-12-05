# Serial queued jobs

Local authoring only: this change submits no jobs and changes no approval envelope.
Use the Karpathy guidelines skill for the narrow implementation and CPU verification.

All ordinary phase, Seal A, file, model, approval and reservation gates still run at render and
runtime. Only independently ready launches can render. Never queue placeholder B0/B1 launches.
Every queued reservation counts its entire SU cap until scheduler reconciliation; no pending or
terminal inference releases SU. A 60-minute decode reserves 2 SU at the approved 2 SU/hour rate.

1. Root records the existing started reservation with `record-submission --approval A
   --reservation R --job-id J`; the job must match the existing start event. Otherwise use the
   actual root submission ID. Positive numeric allocation IDs only, unique across reservations.
2. Render using `render-job --template T --out-dir D --approval A --after-job J
   --code-root APPROVED_ROOT/releases/ARCHIVE_SHA256`. The predecessor must be the recorded,
   unsettled open chain tail. The launch and sbatch script bind the same afterany dependency.
3. Root alone submits the rendered script with **`sbatch --hold SCRIPT`**. Record the actual
   returned allocation ID using `record-submission`, then **`scontrol release JOB_ID`**. Holding
   avoids a race in which runtime starts before root records its identity. Repeat for the next
   independently ready launch, referring to this newly recorded tail.
4. Runtime refuses an incorrect own job ID, nonterminal explicit predecessor (even one with no
   start event), and any other started/unsettled reservation without positive exact allocation
   terminal evidence from bounded `sacct -n -P -X -j ID --format=JobIDRaw,State`. Missing records,
   query failures and running states fail closed. Terminal evidence permits execution while the
   predecessor SU stays conservatively reserved. Root later reconciles actual ElapsedRaw and
   allocated GPU count normally. Cancellation likewise requires actual sacct evidence to settle;
   never fabricate zero usage. Failed predecessors do not bypass the child's independent gates.

## Isolated release staging contract

Do not replace source/configs used by an active job. Stage a separate release containing `src`,
`scripts`, `configs` and `provenance/native_source`, plus any other provenance needed by pinned
paths. Before creating the archive, generate `SHA256SUMS` with standard lines `64hex  relative/path`
for every `src/**/*.py`, `scripts/*.py`, `configs/*.json`, and native provenance file (exclude
`__pycache__`). Extra listed files are verified too. Reject absolute paths, `..`, and symlinks.
Archive this tree; compute archive SHA256; verify the uploaded archive SHA256 before extracting
under `APPROVED_ROOT/releases/<archive SHA256>`. After extraction write that exact SHA256 plus a
newline to `SOURCE_SNAPSHOT_SHA256`. The marker is outside the archive to avoid self-reference.

Render binds both archive identity and the byte SHA256 of `SHA256SUMS`; every gated start verifies
the marker, manifest identity, required coverage and all listed file bytes, and verifies the runtime
was imported from the selected release. The script keeps cwd at approved remote_root (relative
data/approval paths retain their meaning) and uses absolute release `PYTHONPATH`. No release path
or manifest entry may traverse a symlink. The runtime pins loader and decoder script derive their
paths from the selected package tree. Do not modify a staged release; changes need a new archive,
release path, render, and root-managed cancel/resubmit/reconcile cycle.

Example local manifest command, run from the prepared release tree before archive creation:

```bash
python3 - <<'PY'
from pathlib import Path
import hashlib
root = Path('.')
files = set()
for pattern in ('src/**/*.py', 'scripts/*.py', 'configs/*.json', 'provenance/native_source/**/*'):
    files.update(p for p in root.glob(pattern) if p.is_file() and '__pycache__' not in p.parts)
assert files and not any(p.is_symlink() for p in files)
Path('SHA256SUMS').write_text(''.join(
    hashlib.sha256(p.read_bytes()).hexdigest() + '  ' + p.as_posix() + '\n'
    for p in sorted(files)))
PY
```

After creating and independently verifying the archive, root writes the extracted marker using
`printf '%s\n' "$archive_sha" > "$approved_root/releases/$archive_sha/SOURCE_SNAPSHOT_SHA256"`.
The manifest command is deterministic; archive creation and upload remain root's operational step.
