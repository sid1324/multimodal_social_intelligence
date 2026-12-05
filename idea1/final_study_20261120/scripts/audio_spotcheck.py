"""Independent local ASR spot-check; outputs do not replace supplied transcripts."""
import hashlib
import json
from pathlib import Path
from faster_whisper import WhisperModel
import subprocess
import numpy as np
import imageio_ffmpeg

ROOT=Path(__file__).resolve().parents[1]
MODEL=Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf'
rows=json.loads((ROOT/'data/benchmark.json').read_text())
mapping=json.loads((ROOT/'audit/media_integrity.json').read_text())['benchmark_mapping']
sample=[]
for language in ('en','zh'):
    distinct={}
    for row in rows:
        if row['language']==language:
            distinct.setdefault(row['video_file'],row)
    ordered=sorted(distinct.values(),key=lambda r:hashlib.sha256(('audio_spotcheck_v1|20261120|'+r['video_file']).encode()).digest())
    sample.extend((r,'fixed_hash_sample') for r in ordered[:4])
for item in ('en_17','zh_52','en_56'):
    row=next(r for r in rows if r['item_id']==item)
    if not any(r['video_file']==row['video_file'] for r,_ in sample):
        sample.append((row,'targeted_quality_followup'))
model=WhisperModel(str(MODEL),device='cpu',compute_type='int8',cpu_threads=2,num_workers=1,local_files_only=True)
results=[]
for row,selection in sample:
    path=ROOT/'data/media'/mapping[row['item_id']][0]
    decoded=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(path),
                            '-vn','-ac','1','-ar','16000','-f','f32le','pipe:1'],
                           capture_output=True,check=True,timeout=60)
    audio=np.frombuffer(decoded.stdout,dtype=np.float32).copy()
    if not len(audio):
        raise ValueError('No audio samples: '+str(path))
    segments,info=model.transcribe(audio,language=row['language'],beam_size=1,temperature=0,
                                  vad_filter=False,condition_on_previous_text=False)
    segments=[{'start':s.start,'end':s.end,'text':s.text,'avg_logprob':s.avg_logprob} for s in segments]
    result={'item_id':row['item_id'],'selection':selection,'video_file':row['video_file'],
            'supplied_transcript':row['transcript'],'independent_asr':' '.join(s['text'].strip() for s in segments),
            'segments':segments,'duration':info.duration,'language':row['language']}
    results.append(result)
    (ROOT/'audit/audio_spotcheck_progress.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    print(row['item_id'],result['independent_asr'],flush=True)
report={'scope':'ASR diagnostic, not human transcript verification; no transcript/label replacements',
        'model':str(MODEL),'model_sha256':hashlib.sha256((MODEL/'model.bin').read_bytes()).hexdigest(),
        'sample_rule':'4 hash-selected distinct clips per language, plus 3 targeted quality followups',
        'results':results}
(ROOT/'audit/audio_spotcheck.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
