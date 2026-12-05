"""Isolated VideoNorms serializer using the existing checked native boundary.

No historical runtime or sealed experiment is modified. This supports clean
training/evaluation, not a port of SRER to VideoNorms.
"""
from grounded_norm_sft.serializer import Serializer, SerializationError, build_messages

LETTERS=('G','H')
CONDITIONS=('visual_text','text_only','norm_only','frames_norm')
RESERVED=('<|im_start|>','<|im_end|>','<|image_pad|>','<|vision_start|>','<|vision_end|>')

def render_user(record,condition):
    if condition not in CONDITIONS:
        raise ValueError(f'Unknown input condition {condition}')
    # Explicit allowlist: labels, votes, evidence and timestamps are not read.
    culture=record['input']['culture']
    norm=record['specific_norm']
    transcript=record['input']['transcript']
    for name,value in (('culture',culture),('specific_norm',norm),('transcript',transcript)):
        if not isinstance(value,str) or not value.strip():
            raise ValueError(f'Empty/non-string {name}')
        if any(marker in value for marker in RESERVED):
            raise ValueError(f'Reserved template marker in {name}')
    lines=[f'Culture: {culture}',f'Norm to evaluate: {norm}']
    if condition in ('visual_text','frames_norm'):
        lines.append('The image shows eight video frames in chronological order, left to right, top row then bottom row.')
    if condition in ('visual_text','text_only'):
        lines.extend(['Spoken-dialogue transcript:',transcript])
    lines.extend(['Does the depicted interaction adhere to or violate the stated norm?',
                  'G = Adherence.', 'H = Violation.', 'Answer with exactly one letter: G or H.'])
    return '\n'.join(lines)

class VideoNormsSerializer(Serializer):
    def videonorms(self,record,image,*,condition):
        visual=condition in ('visual_text','frames_norm')
        if visual and image is None:
            raise SerializationError('Visual condition requires the verified frame sheet; no text fallback')
        if not visual and image is not None:
            raise SerializationError('Text condition must not receive an image')
        user=render_user(record,condition)
        return self._encode('videonorms_'+condition,record['id'],build_messages(user,image),
                            image,LETTERS,None,user)
