"""Model-independent text quality flags; no automatic label/input changes."""
from collections import Counter
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
clips={}
for path in sorted((ROOT/'data/prepared').glob('*.jsonl')):
    for line in path.read_text().splitlines():
        row=json.loads(line)
        key=row['video_file']
        text=row['input']['transcript']
        record=clips.setdefault(key,{'transcript':text,'split':row['split'],'ids':set()})
        if record['transcript']!=text or record['split']!=row['split']:
            raise ValueError('Inconsistent transcript/split for shared clip')
        record['ids'].add(row['id'])

flags=[]
for clip,record in clips.items():
    text=record['transcript']
    tokens=re.findall(r'\w+',text.casefold())
    grams=Counter(tuple(tokens[j:j+8]) for j in range(max(0,len(tokens)-7)))
    max_repeat=max(grams.values(),default=0)
    repeated_character=bool(re.search(r'(\S)\1{19,}',text))
    schema_markers=[marker for marker in ('verbal_evidence','non_verbal_evidence','specific_norm',
                                         'adherence_label','violation_label','"label":')
                    if marker in text.casefold()]
    if max_repeat>=5 or repeated_character or schema_markers:
        flags.append({'clip':clip,'split':record['split'],'ids':sorted(record['ids']),
                      'eight_token_max_repeats':max_repeat,'character_run_at_least20':repeated_character,
                      'schema_markers':schema_markers,'transcript_chars':len(text)})
out={'scope':'Flagging patterns only; no transcript replacements/exclusions; not an error-rate estimate.',
     'rules':{'eight_word_gram_min_repeats':5,'identical_nonspace_character_min_run':20,
              'schema_markers':'explicit annotation field-name substrings'},
     'unique_clips':len(clips),'flagged_clips':len(flags),'flags':flags}
(ROOT/'audit/transcript_pattern_flags.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
