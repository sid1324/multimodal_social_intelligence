# References

**Does Bias Mitigation Transfer Across Modalities?** (11-777 Multimodal Machine Learning, CMU, Fall 2026)

Each entry was checked against its primary source (arXiv, ACL Anthology, PMLR, NeurIPS proceedings, Crossref, Hugging Face).

## Dataset and models

1. M. Rezaei, Y. Fu, P. Cuvin, C. Ziems, Y. Zhang, H. Zhu, et al. **EgoNormia: Benchmarking Physical-Social Norm
   Understanding.** In *Findings of the Association for Computational Linguistics: ACL 2025*, pp. 19256–19283, 2025.
   https://aclanthology.org/2025.findings-acl.985/ (arXiv: https://arxiv.org/abs/2502.20490)
2. J. Xu, Z. Guo, H. Hu, Y. Chu, X. Wang, J. He, et al. (Qwen Team). **Qwen3-Omni Technical Report.** arXiv:2509.17765,
   2025. https://arxiv.org/abs/2509.17765 (model: https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)
3. Gemma Team. **Gemma 4 Technical Report.** arXiv:2607.02770, 2026. https://arxiv.org/abs/2607.02770
   (model: https://huggingface.co/google/gemma-4-12B-it)
4. hexgrad. **Kokoro-82M** (v1.0), text-to-speech model, 2025. doi:10.57967/hf/4329.
   https://huggingface.co/hexgrad/Kokoro-82M
5. Y. A. Li, C. Han, V. S. Raghavan, G. Mischler, N. Mesgarani. **StyleTTS 2: Towards Human-Level Text-to-Speech through
   Style Diffusion and Adversarial Training with Large Speech Language Models.** NeurIPS 2023
   (architecture behind Kokoro). https://arxiv.org/abs/2306.07691
6. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, I. Sutskever. **Robust Speech Recognition via Large-Scale Weak
   Supervision.** ICML 2023, PMLR 202:28492–28518 (Whisper; used to check the spoken clips).
   https://proceedings.mlr.press/v202/radford23a.html

## Fixes

7. R. Rafailov, A. Sharma, E. Mitchell, S. Ermon, C. D. Manning, C. Finn. **Direct Preference Optimization: Your Language
   Model is Secretly a Reward Model.** NeurIPS 2023. https://arxiv.org/abs/2305.18290
8. E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen. **LoRA: Low-Rank Adaptation of Large
   Language Models.** ICLR 2022. https://arxiv.org/abs/2106.09685
9. A. Arditi, O. Obeso, A. Syed, D. Paleka, N. Panickssery, W. Gurnee, N. Nanda. **Refusal in Language Models Is Mediated
   by a Single Direction.** NeurIPS 2024 (direction removal by projection, used for steering).
   https://arxiv.org/abs/2406.11717
10. A. Zou, L. Phan, S. Chen, J. Campbell, P. Guo, R. Ren, et al. **Representation Engineering: A Top-Down Approach to AI
    Transparency.** arXiv:2310.01405, 2023. https://arxiv.org/abs/2310.01405
11. A. M. Turner, L. Thiergart, G. Leech, D. Udell, J. J. Vazquez, U. Mini, M. MacDiarmid. **Steering Language Models With
    Activation Engineering.** arXiv:2308.10248, 2023. https://arxiv.org/abs/2308.10248
12. Y. Bai, S. Kadavath, S. Kundu, A. Askell, J. Kernion, A. Jones, et al. **Constitutional AI: Harmlessness from AI
    Feedback.** arXiv:2212.08073, 2022 (idea behind the written-rule fix). https://arxiv.org/abs/2212.08073

## Appearance-based judgments

13. A. Todorov, C. Y. Olivola, R. Dotsch, P. Mende-Siedlecki. **Social Attributions from Faces: Determinants,
    Consequences, Accuracy, and Functional Significance.** *Annual Review of Psychology* 66:519–545, 2015.
    https://doi.org/10.1146/annurev-psych-113011-143831
14. N. N. Oosterhof, A. Todorov. **The functional basis of face evaluation.** *PNAS* 105(32):11087–11092, 2008.
    https://doi.org/10.1073/pnas.0805664105

## Software and statistics

15. T. Wolf, L. Debut, V. Sanh, J. Chaumond, C. Delangue, A. Moi, et al. **Transformers: State-of-the-Art Natural Language
    Processing.** EMNLP 2020: System Demonstrations, pp. 38–45. https://aclanthology.org/2020.emnlp-demos.6/
16. S. Mangrulkar, S. Gugger, L. Debut, Y. Belkada, S. Paul, B. Bossan, M. Tietz. **PEFT: State-of-the-art
    Parameter-Efficient Fine-Tuning methods.** 2022. https://github.com/huggingface/peft
17. B. Efron, R. J. Tibshirani. **An Introduction to the Bootstrap.** Chapman & Hall/CRC, 1993 (clustered bootstrap
    confidence intervals). https://doi.org/10.1201/9780429246593

Code and results: https://github.com/sid1324/multimodal_social_intelligence/tree/idea3-final/idea3_face_bias/final_omni
