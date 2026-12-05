import time
from pathlib import Path
from transformers import AutoProcessor
from grounded_norm_sft.serializer import Serializer
from grounded_norm_sft.interventions.data import ManifestInputs, serializer_policy
from grounded_norm_sft.hashing import sha256_file
root=Path.cwd()
processor_path=Path('/tmp/gn-qwen-processor')
pins={'processor_sha256':sha256_file(processor_path/'preprocessor_config.json'), 'template_sha256':sha256_file(processor_path/'chat_template.jinja')}
class Counted:
    def __init__(self): self.calls=0; self.inner=None
    def serialization_policy(self): return serializer_policy(self.inner)
    def normlens(self,*a,**kw): self.calls+=1; return self.inner.normlens(*a,**kw)
    def normbank(self,*a,**kw): self.calls+=1; return self.inner.normbank(*a,**kw)
s=Counted()
from grounded_norm_sft.runtime.model import configure_image_budget
p=AutoProcessor.from_pretrained(processor_path,local_files_only=True,trust_remote_code=False)
configure_image_budget(p)
s.inner=Serializer(p)

start=time.monotonic()
nlpath=root/'private/prepare_normlens_v1/normlens_examples.jsonl'; nbpath=root/'private/prepare_normbank_v1/normbank_examples.jsonl'
nl=ManifestInputs(nlpath,sha256_file(nlpath),s,task='normlens',split='train',pins=pins,image_dir='/Users/siddharthsingh/Documents/Codex/2026-10-17/task/dataset_acquisition_2026-10-21/normlens/release/dataset/image')
nb=ManifestInputs(nbpath,sha256_file(nbpath),s,task='normbank',split='train',pins=pins)
print({'nl_train':len(nl),'nb_train':len(nb),'initial_serializations':s.calls,'init_seconds':round(time.monotonic()-start,3)},flush=True)
for data in (nl,nb):
    for key in list(data)[:3]: data[key]
    print({'task':data.task,'resident':len(data._cache),'serializations_total':s.calls},flush=True)
