# Read-only scheduler diagnosis
Observed 2026-10-25 05:50:06 EDT (UTC−04). No jobs changed.

All eight: PENDING/Priority, GPU-shared, cis260338p, one h100-80 GPU, one node, 12 allocated/requested CPUs and 250G host memory (Slurm GPU-associated defaults; scripts do not explicitly request oversized CPU/memory). No dependency, no remaining hold, EligibleTime 05:45:24. Estimated starts are scheduler predictions, not guarantees.

| Job | Work | Submitted EDT | Predicted start | Walltime cap |
|---|---|---|---|---|
|49813979|H-T seed29|05:44:59|07:00|2h|
|49813980|H-R seed29|05:45:04|07:54:17|2h|
|49813983|F-T seed17|05:45:04|10:14:26|2h|
|49813984|D-T seed17|05:45:07|12:00|2h|
|49813985|H-T seed17 corrected primary evaluation|05:45:09|09:00|30min|
|49813986|H-R seed17 corrected primary evaluation|05:45:09|09:00|30min|
|49813987|Family seed29 profile|05:45:10|12:00|90min|
|49813988|Family seed43 profile|05:45:12|14:00|90min|

Capacity: GPU-shared has 4 fully allocated H100 nodes, 5 mixed H100 nodes and 1 drained H100 node, each 8 GPUs. Mixed CPU availability is not evidence of a free schedulable H100. Other V100/L40S resources are not equivalent validated hardware and were not selected. No alternate compatible idle resource established.

Measured history: H-T/H-R seed17 training 4238/4211 sec (~71 min); successful exports 869/389 sec (~14.5/6.5 min); earlier primary evaluation attempts 138/144 sec (precision-invalid science, timing only). Family seed17 profile 436 sec; mixed seed29/43 profiles 638/1111 sec. Revised evaluation proof adds work; timings do not guarantee new runtimes. Two-hour training requests allow observed runtime plus safety margin. Profile90min and evaluation30min caps are conservative compared with historical samples and might constrain backfill; no evidence shows shortening will improve the predicted start, and no request was changed.

Critical path: corrected seed17 evaluations unlock the first scientifically usable hybrid primary comparison without new training. New training requires actual selected-checkpoint validation, export/fresh reload, evaluation and reporting. Family29/43 profiles additionally precede family training. Therefore batch end15:30 at requested caps is NOT final-study completion. Full multi-seed completion by20:00 is at risk; no reliable final ETA until downstream jobs receive allocation.

Ranked options: (1) preserve current submissions and prioritize existing validated baseline/report plus corrected seed17 primary results as they arrive; no new approval. (2) Prepare exact downstream jobs and dependency chains under existing authority, preserving actual artifact gates/max8; no new scientific approval. (3) Consider documented shorter profile/evaluation caps based on measured evidence, with corresponding reviewed launch/ledger consistency; may improve backfill but increases timeout/retry risk and is not applied in this read-only diagnosis. (4) Different GPU hardware would need explicit compatibility validation and scientific/runtime amendment; not a drop-in fallback. More duplicate jobs do not establish more available capacity.

Budget ledger checked: cumulative consumed25.099444444SU/12.549722222GPUh; eight reserved24SU/12GPUh; committed49.099444444SU/24.549722222GPUh of400SU/200GPUh. No over-reservation. No terminal new jobs to settle.
