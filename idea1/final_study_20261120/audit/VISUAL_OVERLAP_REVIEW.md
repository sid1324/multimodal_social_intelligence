# Visual overlap screening

All 576 clips have eight fixed midpoint frames, sampled independently of labels. The manifests retain clip and sheet hashes and exact seek timestamps. The screening compared 64-bit difference hashes across source groups, requiring at least two matched sample frames on both sides, Hamming distance at most four, and grayscale standard deviation above 15. This is a candidate generator, not a proof of non-overlap.

Seven cross-group candidates were found and visually inspected in overlap_review.jpg:

- Candidates 0–1: iPartment video1 clip3 versus clip4. Same restaurant setting, actors, clothing and camera composition. Treat these directories as related footage if either contributes any training/evaluation examples; do not rely on their different clip-directory names as independent sources. Exact temporal duplication was not established from the thumbnails.
- Candidate 2: Big Bang Theory video3 versus video4. Matches are the common cast promotional end card, rather than observed interaction footage.
- Candidates 3–4: Friends video1 versus video3. Matches are TBS branding end cards.
- Candidates 5–6: Friends video4 versus video5. Matches are common subscription end cards.

End-card matches do not establish duplicated interactions and are not automatically merged as the same episode. They do reveal a media-quality issue: some supplied clips contain substantial non-interaction material. Before freezing model inputs, determine whether these clips are in the annotated cohort and whether annotation time windows identify interaction-only segments. Do not silently remove unfavorable rows after inference.

Annotation follow-up: candidate 5 includes benchmark en_40 (Friends video4, 120–135 seconds; annotated local window 0–9 seconds) and en_56 (Friends video5, 225–end; local window 0–5 seconds). The former's window precedes the outro. The latter's sampled frames show opening/closing branding, while its transcript refers to a stolen sandwich. This is a visual-alignment concern, not proof that the audio lacks the utterance. No example has been removed. A blinded media-quality sensitivity analysis is needed before attributing results to visual grounding.

Unioning annotation parent directories with canonical source upload IDs gives 32 source components, rather than 33 independent upload IDs, because one Friends directory maps to two IDs. This precedes any additional scene-level unions. Both source-group uncertainty and the limitations of sparse visual screening must be reported.
