from copy import deepcopy
import numpy as np
import pytest
from fake_processor import FakeProcessor
from grounded_norm_sft.serializer import Serializer, assert_shared_prefix
from grounded_norm_sft.interventions.alignment import align, AlignmentError
from grounded_norm_sft.interventions.selection import select, SystematicAlignmentFailure
from grounded_norm_sft.interventions.cache import build_record, write_record, read_record
from grounded_norm_sft.schedules import random_support
from grounded_norm_sft.hashing import seed64_from_json


def fixture():
    serializer = Serializer(FakeProcessor())
    s = serializer.normlens('é', 'Run', {'grid': (1,16,16)}, text_only=False)
    ids = dict(image_token_id=serializer.image_token_id, vision_start_id=serializer.vision_start_id,
               vision_end_id=serializer.vision_end_id, merge_size=serializer.merge_size)
    p = np.zeros((16,len(s.input_ids)))
    p[:,s.image_positions] = 1 / 64
    return s, ids, p


def test_ties_and_exact_random_seed():
    s, ids, p = fixture()
    out = select(s,p,**ids)
    assert out.targeted == tuple(range(16))
    seed = seed64_from_json(['random_support_v1',20261022,'é'])
    expected = sorted(np.random.Generator(np.random.PCG64(seed)).permutation(64)[:16])
    assert list(out.random) == expected == random_support('é',64)
    assert out.rows == tuple(range(s.completed_action_row,s.final_prompt_row+1))
    assert s.image_positions[0]-1 not in out.patches


def test_grid_and_boundary_false_positives():
    s,ids,p = fixture()
    bad = deepcopy(s)
    bad.model_inputs['image_grid_thw'] = [[1,16,20]]
    assert select(bad,p,**ids).clean_all_arms
    bad = deepcopy(s)
    bad.input_ids[bad.image_positions[0]] = ids['vision_start_id']
    bad.model_inputs['input_ids'] = [bad.input_ids]
    assert not select(bad,p,**ids).supported
    with pytest.raises(AlignmentError):
        align(s,**dict(ids,image_token_id=ids['vision_start_id']))


def test_nonfinite_empty_and_systemic():
    s,ids,p = fixture()
    p[0,0] = np.nan
    assert select(s,p,**ids).clean_all_arms
    s.action_token_positions = []
    assert not select(s,p,**ids).supported
    with pytest.raises(SystematicAlignmentFailure):
        select(s,p,systemic_alignment_failure=True,**ids)


def test_cache_mismatch_and_immutability(tmp_path):
    s,ids,p = fixture()
    pins = {key:'a'*64 for key in ('model_sha256','processor_sha256','template_sha256','image_sha256')}
    record = build_record(s,p,pins=pins,alignment_ids=ids)
    path = write_record(tmp_path,record)
    assert read_record(path,expected_provenance=record['payload']['provenance']) == record
    wrong = dict(record['payload']['provenance'],model_sha256='b'*64)
    with pytest.raises(ValueError,match='provenance'):
        read_record(path,expected_provenance=wrong)
    record['payload']['support']['targeted'] = [63]
    with pytest.raises(ValueError,match='checksum'):
        write_record(tmp_path,record)


def test_suffix_causality_actual_serializer_fixture():
    s,ids,p = fixture()
    b = deepcopy(s)
    b.input_ids[s.completed_action_row+1] += 100
    b.model_inputs['input_ids'] = [b.input_ids]
    assert_shared_prefix(s,b)
    # Explicit causal attention computation on these actual serialized IDs.
    def reference(x):
        z = np.asarray(x.input_ids,dtype=float)
        logits = z[:,None]*z[None,:]*1e-8
        logits[np.triu_indices(len(z),1)] = -np.inf
        weights = np.exp(logits-np.max(logits,axis=-1,keepdims=True))
        return np.repeat((weights/weights.sum(-1,keepdims=True))[None],16,axis=0)
    pa,pb = reference(s),reference(b)
    assert np.array_equal(pa[:,:s.completed_action_row+1],pb[:,:s.completed_action_row+1])
    assert select(s,pa,**ids).scores == select(b,pb,**ids).scores


def test_padding_video_generic_and_small_support():
    from grounded_norm_sft.interventions.selection import generic_serialized
    serializer = Serializer(FakeProcessor(), visual_range=(1,256))
    s = generic_serialized(serializer,'image',{'grid':(1,16,16)})
    assert s.decoded_action_span == 'Describe what is visible in this image.'
    base,ids,p = fixture()
    base.model_inputs['attention_mask'] = [[1]*len(base.input_ids)]
    base.model_inputs['attention_mask'][0][base.image_positions[0]] = 0
    assert not select(base,p,**ids).supported
    base,ids,p = fixture()
    assert not select(base,p,video_token_id=base.input_ids[0],**ids).supported
    tiny = serializer.normlens('tiny','Run',{'grid':(1,2,2)},text_only=False)
    assert not select(tiny,np.zeros((16,len(tiny.input_ids))),**ids).supported


def test_native_bfloat16_softmax_and_mask_cache_identity(tmp_path):
    torch = pytest.importorskip('torch')
    from grounded_norm_sft.interventions.cache import provenance
    s,ids,_ = fixture()
    torch.manual_seed(17)
    n = len(s.input_ids)
    # Native eager full attention: 16 Q heads, float32 softmax cast to query BF16.
    q = torch.randn(16,n,8,dtype=torch.bfloat16)
    k = torch.randn(16,n,8,dtype=torch.bfloat16)
    from types import SimpleNamespace
    from transformers.models.qwen3_5 import modeling_qwen3_5 as native
    mask = torch.full((n,n),float('-inf')).triu(1).to(q.dtype)
    _, weights = native.eager_attention_forward(SimpleNamespace(num_key_value_groups=1,training=False),
        q[None],k[None],k[None],mask,scaling=8**-0.5)
    p = weights[0]
    row = p[:,s.completed_action_row].float().numpy()
    assert np.max(np.abs(row.sum(-1,dtype=np.float64)-1)) > 2e-5
    assert select(s,p,**ids).supported
    bad = p.clone()
    bad[:,s.completed_action_row] *= 0.5
    with pytest.raises(ValueError,match='probabilities'):
        select(s,bad,**ids)
    pins = {key:'a'*64 for key in ('model_sha256','processor_sha256','template_sha256','image_sha256')}
    first = provenance(s,**pins,**ids)
    path = write_record(tmp_path,build_record(s,p,pins=pins,alignment_ids=ids))
    s.model_inputs['attention_mask'] = [[1]*n]
    s.model_inputs['attention_mask'][0][-1] = 0
    second = provenance(s,**pins,**ids)
    assert first != second
    with pytest.raises(ValueError,match='provenance'):
        read_record(path,expected_provenance=second)


def test_native_suffix_causality_on_serializer_ids():
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace
    from transformers.models.qwen3_5 import modeling_qwen3_5 as native
    s,ids,_ = fixture()
    b = deepcopy(s)
    b.input_ids[s.completed_action_row+1] += 1
    b.model_inputs['input_ids'] = [b.input_ids]
    assert_shared_prefix(s,b)
    torch.manual_seed(23)
    embedding = torch.randn(max(max(s.input_ids),max(b.input_ids))+1,16,8,dtype=torch.bfloat16)
    n = len(s.input_ids)
    mask = torch.full((n,n),float('-inf'),dtype=torch.bfloat16).triu(1)
    def run(x):
        hidden = embedding[torch.tensor(x.input_ids)].permute(1,0,2)[None]
        return native.eager_attention_forward(SimpleNamespace(num_key_value_groups=1,training=False),
            hidden,hidden,hidden,mask,scaling=8**-0.5)
    ya,pa = run(s)
    yb,pb = run(b)
    end = s.completed_action_row+1
    assert torch.equal(ya[:,:end],yb[:,:end])
    assert torch.equal(pa[:,:,:end],pb[:,:,:end])
    assert select(s,pa[0],**ids).scores == select(b,pb[0],**ids).scores
