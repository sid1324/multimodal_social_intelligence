from pathlib import Path
import json,hashlib,shutil
S=Path(__file__).resolve().parents[1];W=S.parent;O=S/'strength_probe_v1';O.mkdir(exist_ok=True);(O/'cache').mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();protocol=S/'reviews/reassessment/strength_matched_probe_protocol.json';ids=json.loads(protocol.read_text())['selected_development_ids'];base=W/'multimodal_social_intelligence/grounded_norm_sft/provenance';old=json.loads((base/'psc_revised_potency_49715255/diagnostic.json').read_text());assign={r['example_id']:r for r in old['assignments']};cp=base/'psc_hybrid_cache_49701255/runs/hybrid_cache/dev_v1';index=json.loads(next(cp.glob('index-*.json')).read_text());remote='/scratch/bjuv/ssingh40/mml_final_20261120/'
for arm in ['B1','H-T','H-R']:
 cfg=json.loads((S/f'development_replay_v1/{arm}_ncsa_preflight.json').read_text());lookup={r['id']:r for r in json.loads((S/f'development_replay_v1/{arm}_preflight_inputs.json').read_text())};rows=[]
 for i in ids:
  r={k:v for k,v in lookup[i].items() if k!='reference_full_logprobs'};entry=index['entries'][i]['action'];cache=cp/'records'/Path(entry['path']).name;assert sha(cache)==entry['sha256'];assert json.loads(cache.read_text())['sha256']==entry['record_sha256'];dest=O/'cache'/cache.name
  if not dest.exists():shutil.copy2(cache,dest)
  assert sha(cache)==sha(dest)
  r.update(cache_path=str(dest.relative_to(W)),cache_file_sha256=sha(dest),selector_pins=old['pins'],assignment=assign[i]);rows.append(r)
 for mode,subset in [('profile',rows[:1]),('full',rows)]:
  inp=O/f'{arm}_{mode}_inputs.json';inp.write_text(json.dumps(subset,indent=2));c=dict(cfg);c.update(mode=mode,inputs=remote+str(inp.relative_to(W)),inputs_sha256=sha(inp),output=remote+str((S/f'runs/strength_probe_v1/{mode}/{arm}').relative_to(W)),max_seconds=1200 if mode=='profile' else 3000,core_sha256=sha(S/'scripts/strength_matched_probe_core.py'),protocol_sha256=sha(protocol),alignment_ids={'image_token_id':248056,'merge_size':2,'vision_end_id':248054,'vision_start_id':248053});(O/f'{arm}_{mode}.json').write_text(json.dumps(c,indent=2))
print('Three arms,32dev IDs, six launch configs, support file and payload hashes verified.')
