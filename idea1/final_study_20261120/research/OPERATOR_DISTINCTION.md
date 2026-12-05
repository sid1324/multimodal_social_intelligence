# What is technically distinct in the implemented operator?

This is a derivation from the current implementation in interventions/endpoints.py, not a claim of priority over all prior literature.

For a full-attention readout at a fixed query row, let A be the native attention coefficients, V the values, M a diagonal mask selecting the source positions, and P the shared output projection including the fixed native gate. Ignoring finite-precision rounding, the operator computes

    (1 - eta) P(AV) + eta P(A(I-M)V)
      = P(A(I-eta M)V).

P is linear in the readout at fixed gate (or affine if a shared projection bias exists). Thus this branch is equivalent in real arithmetic to downweighting selected source values while keeping attention coefficients fixed. Calling it endpoint interpolation does not establish a fundamentally different full-attention operation. FP32 mixing of separately rounded endpoints is an implementation distinction and must not be inflated into scientific novelty.

For Delta recurrence, the state update is linear in the value sequence when queries, keys, decay and beta coefficients are held fixed and initial state is zero. Value masking therefore defines a valid source-excluded recurrence endpoint. However, the subsequent native gated RMS normalization is nonlinear in that readout. Mixing projected normalized endpoints generally differs from normalizing a single mixed recurrent readout. This is a narrower potential distinction from ordinary pre-normalization value attenuation.

Neither branch removes all information about a visual source from the model: keys, queries, gates and upstream contextualized representations remain live. Therefore source-readout attenuation is an accurate description; causal deletion of visual evidence is not. The targeted/random comparison also changes perturbation magnitude when the selected sources contribute different amounts. Same support cardinality alone does not isolate semantic targeting.

A defensible method contribution needs experiments establishing that the targeted support and post-normalization recurrent construction contribute beyond simpler matched regularization. A favorable aggregate NLL contrast without those controls supports utility of the tested configuration, not the strongest mechanism claim.
