# SRER bounded CPU kernel slice

Implemented only in `src/grounded_norm_sft/interventions/`; baseline runtime,
configuration and immutable releases are unchanged. The frozen plan v1.2 remains
authoritative. This slice does **not** make H-T/H-R training operational.

`delta_endpoint` accepts live native post-convolution q/k/v, decay g, beta and z.
It invokes the supplied pinned native chunk recurrence with the same q/k/g/beta
for both endpoints, masking only source values for the excluded scan. It invokes
the actual native `Qwen3_5RMSNormGated` module twice, retaining its epsilon, FP32
RMS calculation, native weight multiplication and FP32 SiLU gate order, before
the native output projection. It never obtains exclusion by BF16 subtraction.
Initial state is None; cache and packed/incremental execution are unsupported.

`full_attention_endpoint` consumes the actual eager clean readout and live native
attention probabilities, including native dropout realization. It masks source
values before multiplying by those same coefficients, then applies the same
sigmoid gate and output projection. It never renormalizes attention.

Both operators mix projected endpoints in FP32 at eta=.25, cast back, and use
`where` to retain exact clean values outside supplied rows. No endpoint,
coefficient or gate is detached. Nonfinite endpoints stop computation.
`dispatch` guarantees a literal native callable bypass for disabled/eta-zero
execution; direct endpoint helpers only implement algebra and are not a complete
native module forward replacement.

`one_site` is an exception-safe, non-global, single-module bridge lifecycle
primitive. Nested sites are refused; original instance/class forward lookup is
restored even on exceptions. It reuses the shared arm guard, including H-Rmatch
training refusal, and accepts all shared registered H-T/H-R/F-T/D-T intervention
arms while rejecting B1. Endpoint APIs validate eta before native work, including
empty supports. It is not yet a tested native mixer integration. Bridges must
remain active through any checkpoint recomputation/backward; concurrent forwards
on the same module and export during an active scope are unsupported.

## CPU evidence

Run `.venv-runtime/bin/python -m pytest tests/test_interventions_native.py -q`.
Tests verify the installed source using existing pinned provenance checks; no
pretrained weights, network, accelerator or job is used. Tiny CPU tests cover:

- Native chunk clean/no-op output and gradient parity through q/k/v/g/beta/z,
  native norm weight and output projection.
- Nonempty-source chunk endpoints against the independent native recurrent
  implementation, including gradient parity.
- Native eager FA coefficients against a second native eager value-excluded
  forward, including gradients through q/k/v/gate/output projection.
- Actual BF16 native chunk-versus-recurrent projected endpoints and gradients at
  scales 1 and 1e-4, with plan elementwise and normalized RMS tolerances.
- Registered family-control scopes and invalid eta rejection with empty/nonempty
  support before any native work.
- Literal disabled dispatch, FP32-to-BF16 endpoint interpolation, exact unchanged
  rows, nonfinite refusal, nested-site refusal and exception restoration.

## Remaining required integration

No production mixer adapter, completed-action/expanded-grid alignment validator,
frozen selector cache or serializer integration is implemented here. Supplied
source/row masks are only shape/disjointness checked; the caller must eventually
prove fixed visual support and completed-action-through-final-prompt causal rows.
Reuse existing `schedules.py` top-k/random-support/site schedules when integrating;
this slice intentionally does not duplicate them. No diagnostics suite, potency
screen, LoRA/checkpoint recomputation integration, whole native mixer/model
output-gradient comparison, CUDA native-kernel equivalence, export/reload
check, or runtime feasibility measurement is claimed. All are still gates before
Seal B or intervention training. H-Rmatch remains refused under the unamended
plan. Native inference/export must run without the bridge scope.

Latest bounded verification: **23 passed** using the command above. CPU BF16
evidence does not establish CUDA fused-kernel parity or 9B operational viability.

## Native mixer bridge integration (bounded CPU slice, 2026-10-23)

The preceding remaining-integration paragraph describes the earlier endpoint-only
slice. `interventions/native_adapters.py` now supplies `native_site`, a temporary,
single-instance bridge for the pinned native `Qwen3_5Attention` or
`Qwen3_5GatedDeltaNet`. Native preprocessing is derived from the pinned
Transformers `modeling_qwen3_5.py` forwards: FA retains native projections,
q/k normalization, RoPE, eager coefficients/dropout and sigmoid gate; Delta
retains native padding treatment, projections, causal convolution, live
beta/decay coefficients, head repetition and gated RMS normalization. The
existing endpoint kernels supply output-endpoint interpolation. Every context
installation verifies the installed Git/source fingerprint through runtime pins.
FA requires the already configured eager backend; this adapter never silently
changes a backend or global function registry. Active interventions reject cache
and packed-sequence arguments. F-T/D-T enforce the corresponding native family;
H-T/H-R accept either family, and H-Rmatch remains refused.

Caller-supplied masks are cloned for stable checkpoint replay and validated for
shape, boolean dtype, disjointness and device before custom preprocessing.
Disabled, eta-zero and empty-support calls use the literal original callable.
The caller MUST keep `native_site` open through loss backward, including every
checkpoint recomputation, then exit before evaluation or export. Exiting early
is not a supported training lifecycle. The context restores the original
instance/class dispatch even after an exception; it adds no learned parameters.

Verification command:

```sh
PYTHONPATH=src .venv-runtime/bin/python -m pytest -q tests/test_interventions_adapters.py tests/test_interventions_native.py
```

**35 passed**, CPU, no pretrained downloads. Twelve new cases run tiny actual
native two-layer `Qwen3_5ForCausalLM` models (Delta + FA), including exact output
and all-parameter gradient parity for native no-ops; exact unchanged earlier
causal rows; nonzero selected-site LoRA gradients under non-reentrant gradient
checkpointing; exact checkpoint-versus-ordinary output/gradient agreement;
actual selected mixer re-entry during backward; exception/family/cache guards;
clean native forward after context exit; and ordinary PEFT safetensors adapter
export. Tiny Delta fixtures deliberately use A_log=-3 and dt_bias=-2 to expose
a measurable recurrent effect; this is synthetic integration evidence, not
pretrained potency evidence. Export here checks ordinary serialization after
restoration, not the full pinned 9B export/reload validation gate.

Still required before intervention training: real processor expanded-grid and
completed-action alignment; frozen selector/support cache; trainer integration
that owns the context through backward; dropout/mixed-precision/GPU runtime and
potency screens; 9B export/reload validation; feasibility and provenance gates.
No operational H-T, trained model, native pretrained potency, performance result
or GPU viability is claimed by these tests.

### CPU selector/alignment/cache slice (2026-10-23)

`interventions/alignment.py`, `selection.py`, and `cache.py` now consume actual
`Serialized` objects and frozen native reference probabilities. Alignment compares
processor token IDs, the actual image token ID, contiguous bracketed image tokens,
processor grid/merge count, action positions, and the final nonpadding prompt row.
Padding and vision boundaries are ineligible; video-bearing inputs are unsupported.
R includes nonpadding rows from completed action through final native prompt prefix.
There is no inferred image-span proxy or final-prompt-row selector.

The selector requires layer 19 and all 16 heads, averages native completed-row
probabilities over actual patches without patch renormalization, and reuses the
shared frozen top-k/tie/PCG64 support rules. It accepts full native attention matrices
or a previously captured completed row. The caller must supply frozen base-model
eval/no-grad reference outputs; these CPU functions cannot establish weight identity
from a tensor alone. Invalid alignment, empty action, fewer than two patches, or
nonfinite reference outputs produce explicit clean-all-arms unsupported records.
Malformed reference tensor dimensions/probabilities raise; an explicitly identified
systematic alignment failure raises a stop exception. No numeric failure threshold
has been introduced. `generic_serialized` delegates to the existing exact serializer.

`build_record` -> `write_record` -> `read_record` forms a usable cache pipeline.
Required immutable SHA256 model/processor/template/image pins accompany exact prompt
IDs/hash, actual grid/hash, token-ID/merge contract, action/final rows, version,
layer/head count, scores, relative targeted/random source indices and absolute patch/R
coordinates. Files are create-only, keyed by provenance hash; checksum/provenance
mismatches and conflicting writes fail closed. Caller-supplied immutable artifact pins
remain launch audit inputs. No labels, answer IDs, or serializer metadata are copied.

Validation: `python3 -m pytest tests/test_interventions_selection.py
 tests/test_serializer.py tests/test_schedules.py` passes **19 tests**. New tests cover
boundary false positives, grid mismatch, padding/video exclusion, tiny support,
nonfinite/empty/systemic cases, deterministic ties/random seed, cache mismatch and
immutability, generic framing, and suffix causality using actual serializer IDs with
an explicit causal attention fixture. This last check is a CPU mathematical/serializer
check, not a frozen Qwen hidden-state/reference-capture validation.

Remaining integration: frozen native layer-19 probability capture (including output-gate
and sink/boundary diagnostics); model/processor artifact audit and full-cache generation;
coverage and first-two-patch inclusion reporting; native hidden-state suffix-causality
check; trainer consumption and systemic-failure audit. No H-Rmatch implementation or
baseline runtime/config changes are included.

Selector follow-up verification: the pinned `.venv-runtime/bin/python -m pytest
 tests/test_interventions_selection.py tests/test_serializer.py tests/test_schedules.py`
passes **21 tests**. This includes actual pinned Qwen3.5 `eager_attention_forward`
with 16 BF16 query heads on serializer-fixture token positions, acceptance of native
BF16 softmax rounding, malformed probability rejection, and identical earlier native
outputs/reference probabilities under later-suffix ID changes. The normalization
validation bound is derived from the native probability dtype's half-epsilon relative
rounding error (`eps/(2-eps)`), without renormalizing probabilities or changing selection.
Cache provenance additionally binds the actual attention mask, image positions, and
visual-token count; changed padding is rejected on verified cache reads. Full frozen
Qwen decoder/processor capture and complete layer-19 cache generation remain pending.

### Frozen reference acquisition and support-cache pipeline (CPU bounded slice)

`interventions.reference.acquire` takes an already supplied, frozen native
`Qwen3_5ForConditionalGeneration` and the actual `Serialized` processor inputs.
It verifies the pinned Transformers distribution/source, native unwrapped base
class, absence of LoRA/adapters and instance forward replacements, frozen
parameters, 32 text layers, all 16 FA query heads at layer 19, supplied eager
backend, multimodal inputs and model/processor image token IDs. It temporarily
uses eval/no-grad and restores each module's original training flag and both
instance hook handles on success or exception. It never changes backend
registries or native forward functions. The Q projection hook uses the native
per-head `[query, gate]` split before sigmoid; the FA output hook observes actual
native probabilities. Only the completed row `[16, prompt_keys]` is retained;
native eager still allocates its normal full attention matrix during the call.
The native `logits_to_keep=1` avoids allocating prompt-length vocabulary logits;
the tiny test verifies exact retained-logit equality against a clean native
`logits_to_keep=1` call (full versus sliced LM-head GEMM shapes can round differently).

`ReferencePipeline(model, serializer, directory, pins=..., alignment_ids=...).run(
serialized, image_id=..., image=..., image_sha256=...)` creates actual immutable
support JSON files through the existing cache module and returns paths, records,
checksummed diagnostic sidecars and cumulative coverage/reasons. `pins` contains
`model_sha256`, `processor_sha256`, and `template_sha256`; image identity is
supplied per call. These declarations require the caller's artifact audit:
this interface does not prove pretrained checkpoint identity from an in-memory
object, and does not load/download weights or processors. Generic queries use
`serializer.selector_generic` and identical processed image tensors/grid;
subsequent actions reuse verified on-disk generic caches after reconstructing
expected native prompt provenance. Changed prompt/processor provenance for the
same image within a pipeline raises. Cache reads verify the full existing
provenance/checksum contract. Labels and caches are rejected as model inputs.

Diagnostics retain native mean sigmoid gate per reference head, patch attention
mass per head (for association with gates), and per-head attention at actual BOS
IDs, prompt start, both vision boundaries, explicitly indexed neighboring
non-patch positions, and the first two actual patches. Adjacent positions are a
diagnostic convention, not an assertion that a measured sink exists there.
Native probability scores alone determine support. Coverage includes unsupported
reasons and first-two-relative-patch inclusion. Alignment/empty-action and
nonfinite reference failures follow the existing clean-all-arms policy;
explicit systemic alignment failure raises without a numeric fallback threshold.

The actual native FP32 fixture exposed an overly narrow normalization check in
the earlier selector: FP32 softmax incurs denominator/exp/division rounding before
output dtype casting. Validation now uses
`(1 + gamma_(n+3)) * (1 + eps_out/(2-eps_out)) - 1 + 16*eps64`, where
`gamma_m = m*u32/(1-m*u32)` and `u32 = eps32/2`. This standard accumulation
allowance changes no probabilities, scores, ranks or support policy. The observed
maximum native row-mass deviation was `1.06869265437e-7`; the old cast-only bound
was about `5.96e-8`. Native FP32 rows pass; a one-percent mass corruption fails.

Validation uses a full 32-layer tiny native Qwen conditional model with 16 heads,
a one-layer vision tower and deterministic synthetic pixel patches through the
serializer fixture. Tests verify exact clean logits and state-dictionary
preservation, actual gate/head order and completed-row probabilities, no gradients,
exception restoration, base/backend rejection, immutable caches/generic reuse,
provenance mismatch, unsupported/nonfinite handling and image/label rejection.
This is CPU implementation evidence, not a real 9B reference cache, learned
potency result, trainer integration or model/data launch authorization.

### Callable CPU training integration (2026-10-23)

`interventions.trainer.HybridTrainer` accepts an already supplied native+LoRA model,
actual frozen `build_training_schedule` output, serialized NormLens/NormBank inputs
and separate vote targets, action support-cache paths, immutable model/processor/template
pins, per-image hashes, alignment IDs, and protocol identity. It loads no weights,
downloads nothing, and starts no GPU job. H-T/H-R/F-T/D-T are implemented; H-Rmatch
refuses. This is a callable CPU integration; CLI and production GPU launching remain
separate work.

The trainer subclasses `runtime.train.B1Trainer`: its clip, AdamW, scheduler, merged
window normalization, and single optimizer update are reused. Each supported input
gets clean CE/2 backward, then perturbed CE/2 backward while `native_site` remains
active through checkpoint recomputation, followed by NormBank CE/4 backward.
Unsupported inputs consume the scheduled ordinal and receive one full clean CE;
eta-zero also skips duplicate clean work. H-R reads the fixed random cache support;
the other arms read targeted support. No EOS or additional training objective is added.
Per-record detached KL/CE differences and nominal/supported site counts are logged
once per update, independently of checkpoint replay.

`interventions.forward.NativeForward` reuses the baseline native forward's frozen
vision eval/no-grad path, uncached execution and batch-one final-row scoring. Cache
provenance is validated before training against each supplied current serialization,
model/processor/template/image pins, grid and alignment IDs. Owned input snapshots
are fingerprinted again before each forward, including pixel tensors; records,
targets and schedule are also checked for mutation. Full pixel-to-JSON fingerprints
are intentionally conservative CPU correctness checks and are a production cost
that must be measured before launch.

`trainer.training_run(directory, clean_dev_callback)` returns the existing
`TrainingRun`; it does not invoke a baseline runner. Resume identity binds arm,
eta, actual schedule, support aggregate, protocol/runtime pins, frozen model bytes,
initial adapter bytes, serialized inputs and targets. Existing safetensors checkpoint
cursor/RNG/optimizer/scheduler contracts are reused. Dev and ordinary export execute
after scoped backward has restored native forwards. These CPU tests establish no
production throughput or scientific potency result and grant no launch authorization.

`tests/test_interventions_trainer.py` exercises the actual 32-layer tiny native model
with all-family LoRA, all four arms, eta-zero exact B1 gradient/loss parity,
unsupported full weighting and ordinal consumption, checkpoint recomputation,
exception cleanup, exact interrupted/resumed weights/optimizer/scheduler/site order,
both-family checkpointing parity, and mutation/identity refusal. Run with the pinned
`.venv-runtime/bin/python -m pytest tests/test_interventions_trainer.py`.

Construction also reuses `runtime.lora.lora_inventory` to reject trainable base
parameters, missing per-layer adapter targets, non-FP32 trainable adapters and a
wrong trainable count. The default count remains the production 18,112,512;
CPU fixtures explicitly supply their scaled count through `expected_lora_total`.
