# Authoring receipt

- Author of all code/tests/docs outside `provenance/` (other than files supplied by the
  manager): Claude Code agent, model ID `claude-opus-5-5` (Opus 5.5). Requested effort: medium
  (as instructed; the agent cannot independently observe its own effort setting).
- Tools available to the author: Read, Write, Edit, Glob, Grep only. No shell, no package
  installation, no network, no SSH, no git operations, no job submission, no GPU.
- No code was executed by the author. Test/run outcomes must come from the orchestrator's native
  result receipts, to be appended below by the orchestrator.
- Real inputs were inspected read-only for schema only: NormLens release (keys/first records),
  NormBank CSV header/rows 1-3 and split/label pattern counts via grep, legacy provisional
  manifest rows 1-2. EgoNormia gold was not inspected.
- Files under `provenance/native_source/` and other pre-existing provenance files were supplied
  by the manager and were not modified.

## Orchestrator receipts

(to be appended by the orchestrator)
