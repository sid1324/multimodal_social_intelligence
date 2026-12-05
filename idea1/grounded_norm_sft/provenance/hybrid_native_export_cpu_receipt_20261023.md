# Bounded hybrid native-export CPU proof

Measured 2026-10-23; author: Codex GPT6.1Sol export subagent, subject to independent Astra review. No GPU, cluster job, network download, production CLI integration, or baseline runtime/config change.

Command from the Semester 3/Multimodal machine Learning workspace:

```sh
multimodal_social_intelligence/grounded_norm_sft/.venv-runtime/bin/python -m pytest -o addopts='' -q -s multimodal_social_intelligence/grounded_norm_sft/tests/test_interventions_export.py
```

Actual final result: **3 passed in 10.44s**, exit 0. Raw output: `hybrid_native_export_cpu_test_20261023.txt`.

The positive test saves the pristine native tiny 32-layer Qwen3.5 multimodal base before wrapping, performs one actual H-T HybridTrainer optimizer update, verifies changed adapters/nonzero LoRA B, then calls `export_native_adapter`. Ten clean native repeated forwards measured floor 0. Two sequential `python -I` subprocesses (PIDs 52893 and 52905) reload the local native base plus ordinary unmerged PEFT adapter. Each verifies no project imports, instance forward overrides, hooks or optional fused kernel packages. Both reproduce all 304 FP32 adapter tensors bitwise, native full-vocabulary-normalized answer log-probs with maximum absolute difference 0, and global argmax with no mismatch. Frozen tolerance was 1e-6. Source/saved-file/child tensor comparisons are separate checks.

Negative tests cover empty identity/fixture sets, nonfinite image fixture, active SRER scope, floor above 1e-4 and nonfinite adapter. Mixed source training/eval flags survive success and a simulated high-floor failure. Fixtures contain no labels/EOS targets; the test saves an explicitly synthetic processor asset receipt because its existing serializer uses a fake processor. This is not a real pretrained processor round-trip test.

Callable requires protocol/model/processor/template identities and a pristine local native base; accepts explicit child CPU/CUDA device, base dtype and native-fallback backend policy, without silent fallback. CPU is the only measured device here. Parent model remains resident during sequential children: later production integration must budget parent-plus-child memory or move the source to CPU before calling. This proof does not establish 9B/GPU memory feasibility, performance, real-data correctness, source-pin sealing, pilot authorization or behavioral efficacy. Runtime callers remain responsible for immutable asset verification and meaningful fixed fixtures.
