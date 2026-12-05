# Verified initial findings

These are audit results, not the final publication decision.

Both supplied archives passed ZIP CRC checks. All 576 MP4 files passed full video/audio-stream decoding with FFmpeg. All 542 benchmark items map uniquely to a supplied video. There are 576 distinct file hashes; this does not exclude re-encoded or overlapping footage.

The benchmark has 346 clip paths and 33 canonical YouTube source IDs. The full annotation CSV contains 3,035 rows over 515 clip paths and overlaps every benchmark clip. One parent directory maps to two source IDs. Therefore splitting only by row, clip or unnormalized YouTube URL would not establish independence. All related sources and parent directories need union grouping before any split, followed by visual-overlap checks.

The frozen NormLens manifest was found locally under prepare_normlens_v1; its SHA256 exactly matches the sealed post-overlap manifest. Re-running the original scorer reproduced the corrected seed-17 results:

| Arm | Conditional vote NLL | Hard-label accuracy | Wrong/Okay accuracy |
|---|---:|---:|---:|
| Clean B1 | 0.634433 | 79.56% | 76.47% |
| Targeted H-T | 0.610443 | 80.66% | 74.87% |
| Random H-R | 0.632882 | 79.93% | 75.94% |

H-T minus B1 NLL: −0.023989, image-group bootstrap 95% CI [−0.042919, −0.005879]. H-T minus H-R: −0.022439, CI [−0.037578, −0.006146]. The frozen scorer uses 2,000 replicates, seed 20261021, 291 examples and 253 image groups.

This verifies a favorable single-seed primary NLL result. It does not establish seed robustness. The Wrong/Okay accuracy declines under H-T, while its Impossible prediction rate on that subset increases from 11.23% to 14.97%. Consequently the headline gain cannot yet be described as improved contextual norm discrimination or causal grounding. The original primary endpoint remains unchanged; these diagnostics explain the scope of its gain.

The local prediction inventory contains development predictions for clean seeds 29 and 43, but no corresponding held-out matched three-arm results. Remote inventory remains necessary. PSC SSH has returned network unreachable on standard and IPv4 connections outside the sandbox. No new GPU jobs have been submitted.

Reproduction: run scripts/rescore_historical.py with the study virtual environment. Machine-readable provenance and results are in historical_rescore.json; media and annotation receipts are in media_integrity.json and annotation_groups.json.
