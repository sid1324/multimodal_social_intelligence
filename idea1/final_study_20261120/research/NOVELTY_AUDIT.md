# Novelty audit: current publication NO-GO

Novelty requires a substantive distinction from prior work, not a new acronym or application dataset. Publication readiness is separate from statistical significance.

## Closest verified source so far

Wang et al., *Mitigating Hallucinations in VLMs: Enhancing Visual Attention via Head-Wise Perturbation*, Findings ACL 2026. [Paper and metadata](https://aclanthology.org/2026.findings-acl.1016/), [PDF](https://aclanthology.org/2026.findings-acl.1016.pdf).

HWP trains with continuous multiplicative uniform noise on attention-head outputs and emphasizes text tokens identified as visually sensitive through image/noise logit comparisons. It shares the motivation of reducing concentrated reliance and improving visual use through training-time perturbation. This defeats a broad novelty claim that perturbing visual attention during training to encourage grounding is itself new.

The implemented project instead selects visual source positions and mixes clean and source-excluded readout endpoints, including a recurrent Delta pathway alongside full attention. That is a potential narrower technical distinction. It still needs prior-art coverage, an explicit mathematical comparison, and empirical evidence that this distinction matters. Merely transferring a regularization idea to a newer backbone is insufficient.

Status: this initial comparator finding is supplemented below. The current publication recommendation is NO-GO on the available evidence; the full primary experiment is now complete and unfavorable to curriculum; final report closure and secondary evaluations remain pending.

## Other verified primary sources

| Prior work | Relevant overlap | Distinction that remains to test |
|---|---|---|
| [Dropout Decoding, NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/db48d94a42706019262ed8304fa658c5-Abstract-Conference.html) | Selectively masks visual input tokens using uncertainty and ensembles decoding contexts. Visual-token suppression for reliability predates this study. | It is inference-time uncertainty-guided input masking, whereas the implemented regularizer trains with selected readout endpoints and uses clean inference. This is a descriptive distinction, not evidence of superiority. |
| [CoCoT, revised August 2026](https://arxiv.org/html/2507.20409v3) | Structures social reasoning into perception, situation and norm; also fine-tunes models on structured traces and evaluates without the scaffold. | Across-dataset training order differs from within-example reasoning structure. The proposal's characterization of CoCoT as merely prompting is now incomplete. A new curriculum claim must compare the actual current paper, not that outdated shorthand. |
| [VideoNorms, revised July 2026](https://arxiv.org/abs/2510.08543) | Evaluates cultural norm judgments, evidence and modality ablations in US/Chinese clips. | Access to author-provided clips and using their dataset are not new dataset contributions. Controlled transfer/ordering or a supported regularization mechanism must carry this project's contribution. |

The implementation-level derivation is in OPERATOR_DISTINCTION.md. Its FA equivalence means endpoint terminology cannot by itself establish a novel FA operator. The Delta normalization distinction needs a corresponding ablation, rather than a claim that every numerical implementation difference is a publishable mechanism.

Search log through November 21, 2026: training-time visual head perturbation; visual-token uncertainty dropout; targeted attention dropout; NormBank/NormLens curriculum; VideoNorms/EgoNormia transfer; source exclusion and value dropout in Gated DeltaNet. No exact match to the full proposed cross-dataset sequence or combined FA/Delta endpoint implementation was identified in these searches. This limited negative search result is not proof of priority. Some DropKey primary pages returned HTTP403; their full methods have not been used to assert equivalence.


## Additional operator-level prior art checked

[DropAttention (2019), section4](https://arxiv.org/pdf/1907.11065) explicitly drops entire attention columns/value vectors or individual attention entries, including contiguous regions, and renormalizes remaining weights. Therefore source/value suppression in attention predates this project. The present deterministic targeted partial attenuation, selected query rows, and no-renormalization endpoint construction differ from that recipe; this is not a claim of exact equivalence to the published full algorithm.

[DropKey (CVPR2023; arXiv section3)](https://arxiv.org/pdf/2208.02646) uses stochastic masking before softmax, equivalently normalizing the retained masked attention mass. Its equation1 has a sample-dependent denominator; the present fixed-coefficient FA attenuation does not. It is a relevant family comparator, not an algebraically identical operator. The arXiv methods were accessible even though earlier CVF accesses failed.

These readings strengthen the need for a simple value-attenuation baseline and a targeted-support/strength control. They do not establish that the exact combined FA/Delta recipe was previously published. The current defensible novelty decision is that a sufficiently substantial, empirically supported contribution has not yet been demonstrated.


## H1 curriculum-specific prior art (November21)

[UnIVAL: Unified Model for Image, Video, Audio and Language Tasks, TMLR2023](https://openreview.net/pdf/f314a33cd75a8f4aa196c53e507a47549b052793.pdf), section3.5 and appendixF/Figure5, explicitly progresses from language pretraining to image-text and then video-text. Its comparison adds video while retaining earlier modalities and studies efficiency against joint training. Thus text→image→video progression is not a new general training principle. Our fixed-exposure, disjoint source-block SFT comparison and social-norm transfer endpoint differ; those differences need useful empirical results and appropriate controls to support a contribution. This finding does not prove the exact NormBank→NormLens→VideoNorms experiment already exists.

[Exploring Curriculum Learning for Vision-Language Tasks, BabyLM2024](https://aclanthology.org/2024.conll-babylm.6.pdf), sections3.3-4, uses noun counts to rank image-caption pairs, then grows the available training pool through four difficulty quartiles. Its text-pretrained variants learn from text before image-caption training. This differs from our disjoint dataset blocks and matched per-example exposure. Its reported seed is0, and its evaluation includes Winoground, VQAv2 and text benchmarks rather than social-norm transfer. This full-method reading confirms broad curriculum overlap without establishing an identical experiment. It also cautions against describing our fixed block sequence as a demonstrated easy-to-hard difficulty curriculum: difficulty was not measured.

The H1 novelty assessment must be separate from H2's attention-perturbation prior art. A significant H1 result can be useful empirical evidence without making the broad curriculum principle novel.


[ViStruct (EMNLP2023)](https://aclanthology.org/2023.emnlp-main.824/) trains a vision-language model with a curriculum from simpler visual concepts to structured events, using code representations. Its abstract supports overlap with the general motivation that simpler grounding tasks help more complex ones. It does not establish an identical norm-dataset sequence or the same fixed-exposure comparison. This is additional broad prior art, not evidence about H1 utility by itself. The completed fixed H1 comparison separately finds curriculum below mixture by 5.00 percentage points (95% source-group bootstrap interval [-7.94, -2.13]); all three seed differences are negative. This supports an unfavorable effect for this tested setup, while the novelty boundary follows from the prior-art comparison.
