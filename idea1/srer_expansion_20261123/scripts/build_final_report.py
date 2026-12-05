from pathlib import Path
import json,sys,hashlib
from xml.sax.saxutils import escape
S=Path(__file__).resolve().parents[1];sys.path.insert(0,str(S/'scripts'))
from transfer_pair import load_run
from transfer_score import score
base=S/'audit/aws_snapshots/20261124T1120Z/extracted/srer_expansion_20261123/runs/transfer_aws_attempt3'
lock=json.loads((S/'audit/transfer_three_arm_amendment.json').read_text())
summary={}
for dataset in ['videonorms','egonormia']:
 gold=[json.loads(l) for l in (S/lock['cohorts'][dataset]['files']['gold']['path']).read_text().splitlines()]
 summary[dataset]={}
 for arm in ['B1','H-T','H-R']:
  _,pred=load_run(base/dataset/arm);rows=score(dataset,gold,pred)
  stats={'n':len(rows),'mean':sum(r['score'] for r in rows)/len(rows)}
  for k in ['accuracy','answer_mass','full_vocabulary_nll','parse_valid']:
   if k in rows[0]:stats[k]=sum(r[k] for r in rows)/len(rows)
  if dataset=='videonorms':
   labels={g['id']:g['label'] for g in gold};stats['strata']={}
   for label,subset in [('English',[r for r in rows if r['id'].startswith('en_')]),('Chinese',[r for r in rows if not r['id'].startswith('en_')]),('adherence',[r for r in rows if labels[r['id']]==0]),('violation',[r for r in rows if labels[r['id']]==1])]:
    stats['strata'][label]={'n':len(subset),'nll':sum(r['score'] for r in subset)/len(subset),'accuracy':sum(r['accuracy'] for r in subset)/len(subset)}
  summary[dataset][arm]=stats
(S/'results/descriptive_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
styles=getSampleStyleSheet();styles['BodyText'].fontSize=9.5;styles['BodyText'].leading=13;styles['BodyText'].allowOrphans=0;styles['BodyText'].allowWidows=0;styles['Heading2'].keepWithNext=True
story=[]
def p(t):story.append(Paragraph(t,styles['BodyText']));story.append(Spacer(1,7))
def h(t):story.append(Paragraph(t,styles['Heading2']))
def table(rows,widths):
 t=Table([[Paragraph(str(v),styles['BodyText']) for v in row] for row in rows],colWidths=widths,repeatRows=1,splitByRow=0)
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5edf4')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.5,colors.grey),('BOTTOMPADDING',(0,0),(-1,-1),7)]));story.append(t);story.append(Spacer(1,8))
story.append(Paragraph('Does targeted SRER transfer to social-norm judgments?',styles['Title']))
p('Final course-study report and research-paper draft | 24 November 2026<br/>Original midterm regularizer extension; one training seed; completed fixed transfer evaluation.')
h('Abstract')
p('We evaluate the original targeted SRER configuration against matched clean training and an equal-cardinality random-support control. All three Qwen3.5-9B adapters use seed17, three epochs and261 updates, with selection by the original clean development negative log-likelihood (NLL). Evaluations cover542 VideoNorms examples in32 source groups and a prospectively fixed400-item EgoNormia cohort in348 groups. Targeted SRER changes VideoNorms conditional binary NLL by+0.00460 relative to clean training (lower is better) and EgoNormia sensible-set intersection-over-union (IoU) by+0.02675 (higher is better). None of the four prespecified contrasts excludes zero under the98.75% source-cluster bootstrap intervals used for multiplicity control. Targeted SRER also does not establish an advantage over random support. These results do not substantiate a general transfer-improvement or targeting-specificity claim. They support an auditable, bounded negative/inconclusive transfer study rather than a positive-method publication claim.')
h('1. Research question and scope')
p('The motivating midterm finding concerned SRER regularization. This extension asks whether that fixed method transfers to larger social-norm benchmarks. It does not test the separate curriculum-versus-mixture hypothesis and does not substitute Omni or curriculum checkpoints. The user prioritized one seed and larger evaluation cohorts; uncertainty here describes source sampling conditional on these trained adapters, not training-seed robustness. Previously exposed pilot results motivated the study but are not pooled into the new confirmatory estimates.')
h('2. Method preserved from the midterm')
p('SRER uses frozen-reference support selection and a training-time intervention at a scheduled mixer site. The selector reads the frozen base model in evaluation/no-gradient mode at full-attention layer19, averages all16 query heads over image tokens at the completed action row, and selects the top25% of image-token support. H-R uses equal-cardinality deterministic random support. This is model-derived support, not annotated causal evidence. Cached action/generic records preserve the original selection protocol; neither transfer labels nor transfer outcomes choose support.')
p('For a designated output row, the endpoint is y = y_clean + eta (y_excluded - y_clean), with eta=0.5 from the original approved dose amendment. Full attention zeros selected value contributions while retaining native attention coefficients, without renormalization. The Delta branch recomputes the native recurrence with selected source values zeroed while sharing live coefficients, then applies native normalization/gating and output projection before interpolation. It is not ordinary attention-probability dropout, and the two branches need not have equal perturbation strength. Clean inference has no intervention hooks.')
p('B1 is clean supervised adaptation. H-T and H-R preserve the original equal clean/perturbed loss weights; NormBank retention has weight0.25. The BF16 base uses FP32 LoRA adapters (rank16, alpha32, dropout0;18,112,512 trainable parameters), Adam settings from the frozen source, learning rate0.0001, effective batch16, and three epochs/261 updates. All arms use identical initialization, training input identity, measured hardware profile and seed17. The selected checkpoint minimizes clean development conditional NLL at epoch boundaries, with ties resolved toward the earlier epoch. No transfer endpoint selects a checkpoint.')

h('3. Data and fixed evaluation')
table([['Dataset','Cohort / independent grouping','Primary endpoint'],['VideoNorms','542 rows;32 connected source groups;273 English and269 Chinese','Conditional binary NLL; lower is better'],['EgoNormia','400 pre-action examples;348 UUID groups','Native free-generation sensible-set IoU; higher is better']],[100,235,150])
p('VideoNorms receives culture, norm, supplied transcript and an eight-frame contact sheet. It does not receive raw audio. EgoNormia receives the original pre-action sheet and sensible-action prompt, with greedy generation up to256 new tokens. Invalid parses score zero; the original valid-empty/empty rule is retained. The full1853-item Ego candidate manifest existed, but only400 production-verified media sheets were available. This fallback was registered before new outcomes; the missing1453 examples were not filtered by model performance.')
p('Training uses1395 NormLens training examples,296 development examples and4185 distinct scheduled NormBank draws. Neither transfer benchmark is a direct fine-tuning source. A recorded exact eight-word overlap screen found no candidates against those scheduled training texts; this does not establish semantic, visual or pretraining non-overlap. Researcher exposure to benchmarks is disclosed, so the study should not be described as a pristine unseen benchmark discovery.')
h('4. Validation and statistical design')
p('All arms ran on the same AWS L40S tier with the accepted pinned Python/package/modeling implementation, historical image decoding and BF16/FP32 policy. Eight native acceptance checks covered inventory alignment, source algebra, prefix isolation, endpoint gradients, checkpoint/recomputation equivalence, same-environment resume, disabled repeats and BF16 reference behavior. The complete historical input audit and longest-input update profiles passed before scientific training. Every final export was independently verified against all three epoch checkpoints, the original selection rule, FP32 adapter equality and two separate clean reload proofs.')
p('The four confirmatory contrasts are H-T minus B1 and H-T minus H-R on each dataset. Whole source groups are resampled in paired fashion, preserving the example-weighted estimand. We use20,000 bootstrap replicates, RNG seed20261123, and98.75% two-sided percentile intervals (four-test Bonferroni family alpha0.05). Ordinary95% intervals are descriptive. Coverage is approximate and depends on the grouping assumptions, especially the32 VideoNorms groups. Frames, annotator votes and rows are not treated as independent replicated training experiments. No post-result sample expansion, endpoint replacement, missing-item deletion or multiplicity reduction occurred.')
h('5. Completed results')
table([['Dataset / mean','B1','H-T','H-R']]+[[ds, f"{summary[ds]['B1']['mean']:.6f}",f"{summary[ds]['H-T']['mean']:.6f}",f"{summary[ds]['H-R']['mean']:.6f}"] for ds in summary],[185,100,100,100])
rows=[['Contrast','Difference','98.75% interval']]
for prefix in ['VN','Ego']:
 for arm in ['B1','H-R']:
  r=json.loads((S/'results'/f'{prefix}_HT_vs_{arm}.json').read_text());lo,hi=r['ci98_75_bonferroni_four_tests'];rows.append([f'{prefix}: H-T minus {arm}',f"{r['difference_target_minus_baseline']:+.6f}",f'[{lo:+.6f}, {hi:+.6f}]'])
table(rows,[195,95,195])
p('No corrected interval excludes zero. VideoNorms point estimates slightly favor both comparators over H-T. EgoNormia improves by2.675 IoU percentage points versus B1, but only0.25 points versus H-R. Thus an apparent gain over clean adaptation does not establish that targeted support is the source of the gain. These intervals do not demonstrate equivalence, rule out all useful effects, or prove every SRER configuration ineffective.')

h('Descriptive 95% intervals (not the confirmatory threshold)')
for prefix in ['VN','Ego']:
 for arm in ['B1','H-R']:
  r=json.loads((S/'results'/f'{prefix}_HT_vs_{arm}.json').read_text());lo,hi=r['ci95'];p(f'{prefix}, H-T minus {arm}: [{lo:+.6f}, {hi:+.6f}].')
h('6. Diagnostics and limits')
for ds in summary:
 for arm,v in summary[ds].items():
  extra=', '.join(f'{k}={x:.4f}' for k,x in v.items() if k not in ('n','mean','strata'));p(f'{ds} / {arm}: {extra}.')
table([['VN stratum','N','B1 NLL','H-T NLL','H-R NLL']]+[[label,summary['videonorms']['B1']['strata'][label]['n']]+[f"{summary['videonorms'][arm]['strata'][label]['nll']:.4f}" for arm in ['B1','H-T','H-R']] for label in ['English','Chinese','adherence','violation']],[130,40,105,105,105])
p('Stratum estimates are descriptive only; they do not define new confirmatory tests or a winning subset. Per-stratum accuracy is preserved in descriptive_summary.json.')
p('The probability-mass diagnostics accompany conditional VideoNorms NLL so that restricted answer normalization does not conceal low legal-answer mass. Parse validity accompanies Ego IoU. These diagnostics are descriptive and do not replace the registered endpoints. Machine-readable per-example scoring and the four paired analysis records are preserved for independent inspection.')
p('Principal limitations are one training seed; a400-item Ego subset fixed by media availability; only32 VideoNorms source clusters; prior benchmark exposure; unresolved fine-grained Ego source metadata; and no new strength-matched random control or separate full-attention/Delta ablation. Equal support cardinality is not equal perturbation magnitude. These datasets test norm adherence and contextual action-set judgment, not general social intelligence. The extension did not add raw-audio modeling or a fresh NormLens confirmatory replication.')
h('7. Prior art and bounded novelty assessment')
p('Regularizing attention is established prior art. DropAttention [1] regularizes attention weights; Scheduled DropHead [2] drops entire heads during training; DropKey [3] studies key-side dropout for vision transformers. A recent sPMC preprint [4] selectively guides text-to-image attention toward segmentation-derived relevant regions. These works prevent a broad claim that targeted visual-attention regularization itself is new.')
p('A narrower candidate contribution is the frozen support selector combined with matched value-exclusion/interpolated endpoints across full-attention and Delta mixers, applied to grounded norm judgments. That is a candidate distinction, not a verified first-of-its-kind claim. The current search is a bounded primary-source audit, not an exhaustive novelty proof or patent clearance. sPMC uses attention guidance toward spatial priors, whereas this implementation attenuates selected evidence during training; conceptual overlap still requires explicit discussion. Missing branch and strength controls, together with the null targeting contrast, limit mechanistic claims.')
h('8. Publication decision')
p('<b>NO-GO for a paper claiming that the original targeted SRER method reliably improves transfer or outperforms random regularization.</b> None of the four registered comparisons supports that claim at the chosen correction level. A course report or transparent negative-results/replication manuscript is supportable; venue acceptance is not established. Continued method development would require a new prospective experiment, with development-only decisions, strength-matched and branch controls, and later seed replication if resources permit. Those are future tests, not additional work silently added to this completed evaluation.')
h('9. Execution, preservation and resource closure')
p('Preserved technical failures include Mac metadata contamination of an initial inventory, an inherited CUDA-library mismatch repaired by unsetting LD_LIBRARY_PATH, an NCSA profile time limit, and a conservative controller that counted completed arms again. The last issue was repaired only after terminal verification and independent completed-export proofs, using an isolated accounting copy with the scientific runner byte-identical. No failed scientific examples were removed or acceptance tolerances relaxed. All six cells finished, and all trained checkpoints, exports, prediction identities, receipts and failure logs have local hashed archives with COMPLETE markers.')
p('Redundant study-only NCSA fallback jobs24443180/24443181 are confirmed cancelled; unrelated jobs were untouched. AWS shutdown was issued successfully at approximately11:23UTC on24November and SSH subsequently timed out. The IAM role denies DescribeInstances, so the EC2 control-plane stopped state and final bill remain unverified. The disk was not terminated. No further GPU work is needed for this completed protocol.')

h('References and reproducibility')
refs=[('1','DropAttention: A Regularization Method for Fully-Connected Self-Attention Networks (2019)','https://arxiv.org/abs/1907.11065'),('2','Scheduled DropHead: A Regularization Method for Transformer Models (Findings EMNLP2020)','https://aclanthology.org/2020.findings-emnlp.178/'),('3','DropKey for Vision Transformer (CVPR2023)','https://openaccess.thecvf.com/content/CVPR2023/html/Li_DropKey_for_Vision_Transformer_CVPR_2023_paper.html'),('4','Mind What Matters for Reasoning: Aligning Cross-Modal Attention via Selective Probability Mass Concentration (preprint,2026)','https://arxiv.org/abs/2609.29940')]
for num,title,url in refs:p(f'[{num}] {title}. <link href="{url}" color="blue">Primary source</link>.')
p('Prior-art pages and abstracts were checked on24November2026. The DropKey proceedings search record was available; direct HTML retrieval returned403. No claim in this report depends on reproducing its experiments. The sPMC item is identified as a preprint, not assumed peer-reviewed.')
p('Study directory: srer_expansion_20261123. The frozen statistical specification is audit/transfer_three_arm_amendment.json, SHA256953980ceef6693194df324c471e84ee97e8cd977dd3dcbb17572e4e93b50fe71. Read transfer_PROTOCOL.md for input/endpoint definitions. Exact native source and environment identities are embedded in the accepted receipts and each prediction identity.')
p('Primary numerical evidence: results/VN_HT_vs_B1.json; results/VN_HT_vs_H-R.json; results/Ego_HT_vs_B1.json; results/Ego_HT_vs_H-R.json. Descriptive means and diagnostics: results/descriptive_summary.json. Reproduce pair admission and source-cluster inference using scripts/transfer_pair.py with the exact frozen inputs, gold hash and amendment hash. Its strict admission checks reject incomplete cohorts or unmatched training identities.')
p('Final prediction archive: audit/aws_snapshots/20261124T1120Z/final_evaluation.tar.gz. Per-arm training/export archives reside in audit/aws_snapshots/20261124T0650Z,20261124T0835Z and20261124T1020Z. Each COMPLETE marker records the archive hash. Raw predictions remain distinct from scorer-only gold. No API keys or SSH private keys are part of these study archives.')
p('Reporting disposition: the computational question is answered within the fixed protocol. The results do not justify the intended positive-method claim; they remain useful evidence for deciding whether to invest in a newly designed mechanism study. This draft is suitable for author review, not represented as a submitted or accepted paper.')
def footer(c,d):
 c.setFont('Helvetica',8);c.drawString(54,30,'SRER transfer study | fixed seed17 | 24 November2026');c.drawRightString(558,30,str(d.page))
path=S/'output/pdf/SRER_final_report_and_paper_draft.pdf'
SimpleDocTemplate(str(path),title='SRER transfer study: final report and paper draft',author='Siddharth Singh',pagesize=(612,792),leftMargin=54,rightMargin=54,topMargin=48,bottomMargin=48).build(story,onFirstPage=footer,onLaterPages=footer)
print(path)
