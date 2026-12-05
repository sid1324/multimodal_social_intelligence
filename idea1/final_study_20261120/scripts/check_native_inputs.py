"""CPU acceptance of all prepared VideoNorms inputs with the pinned processor."""
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent/'multimodal_social_intelligence/grounded_norm_sft'
sys.path.insert(0,str(PROJECT/'src'))
from grounded_norm_sft.runtime.pins import load_pins,verify_transformers
from grounded_norm_sft.runtime.model import load_processor
from grounded_norm_sft.runtime.ego import configure_ego_processor
from grounded_norm_sft.serializer import answer_token_ids
from videonorms_runtime import VideoNormsSerializer

pins,pins_sha=load_pins()
transformers_receipt=verify_transformers(pins)
processor,receipt=load_processor(str(ROOT/'data/processor'),pins,require_pin=True)
configure_ego_processor(processor)
serializer=VideoNormsSerializer(processor,visual_range=(512,512),max_tokens=1280)
frames=json.loads((ROOT/'audit/frame_manifest.json').read_text())
by_path={r['clip_path']:r for r in frames}
records=[]; errors=[]; ids_by_condition={}
for manifest in sorted((ROOT/'data/prepared').glob('*.jsonl')):
    for line in manifest.read_text().splitlines():
        row=json.loads(line)
        matched=[f for p,f in by_path.items() if p.endswith('/'+row['video_file'])]
        if len(matched)!=1:
            raise ValueError('Nonunique media mapping: '+row['video_file'])
        frame=matched[0]; sheet=ROOT/frame['sheet_path']
        if hashlib.sha256(sheet.read_bytes()).hexdigest()!=frame['sheet_sha256']:
            raise ValueError('Frame-sheet hash drift')
        with Image.open(sheet) as image:
            if image.size!=(1024,512):
                raise ValueError('Unexpected sheet geometry')
            for condition in ('visual_text','text_only','norm_only','frames_norm'):
                try:
                    ser=serializer.videonorms(row,image if condition in ('visual_text','frames_norm') else None,condition=condition)
                    expected=ids_by_condition.setdefault(condition,ser.answer_token_ids)
                    if ser.answer_token_ids!=expected:
                        raise ValueError('Answer-token IDs differ between examples')
                    # Verify every native class letter at the same final-prefix boundary.
                    all_ids=answer_token_ids(processor.tokenizer,ser.expanded,tuple('ABCDEFGH'))
                    if len(set(all_ids))!=8:
                        raise ValueError('Native label tokens are not distinct')
                    records.append({'manifest':manifest.name,'id':row['id'],'condition':condition,
                                    'tokens':len(ser.input_ids),'visual_tokens':ser.num_visual_tokens,
                                    'prompt_sha256':ser.prompt_sha256,'answer_token_ids':ser.answer_token_ids})
                except Exception as exc:
                    errors.append({'manifest':manifest.name,'id':row['id'],'condition':condition,
                                   'error_type':type(exc).__name__,'error':str(exc)})
report={'scope':'CPU native processor/tokenizer acceptance only; no model forward or GPU acceptance',
        'max_prompt_tokens':1280,'visual_token_range':[512,512],
        'pins_sha256':pins_sha,'transformers':transformers_receipt,'processor':receipt,
        'accepted':len(records),'failures':errors,'records':records}
(ROOT/'audit/native_input_acceptance.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'accepted':len(records),'failed':len(errors),'first_errors':errors[:4],
                  'max_tokens':max((r['tokens'] for r in records),default=0),'answer_ids':ids_by_condition},indent=2))
if errors:
    raise SystemExit(1)
