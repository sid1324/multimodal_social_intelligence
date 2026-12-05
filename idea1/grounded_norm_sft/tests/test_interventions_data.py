"""Pinned schema fixtures and bounded serialization, using no pretrained weights."""
from copy import deepcopy
from test_interventions_reference import setup
import pytest
import torch
from grounded_norm_sft.interventions.data import ManifestInputs, fingerprint
from grounded_norm_sft.io_utils import write_once_jsonl
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.serializer import Serialized

PINS = {'processor_sha256': 'a'*64, 'template_sha256': 'b'*64}


class Serializer:
    def serialization_policy(self):
        return {'version': 1, 'max_tokens': getattr(self, 'max_tokens', 10)}

    def __init__(self):
        self.calls = 0

    def normbank(self, key, setting, behavior, constraints):
        self.calls += 1
        return Serialized('normbank', key, setting, behavior, [1, 2],
                          {'input_ids': torch.tensor([[1, 2]]), 'attention_mask': torch.ones(1, 2)}, 1, [3, 4, 5])


def bank(tmp_path, serializer=None, capacity=2):
    path = tmp_path / 'bank.jsonl'
    sha = write_once_jsonl(path, [dict(example_id=str(i), setting='home', behavior='Run',
        constraints='', split='train', label_probs=[.2,.3,.5], private_gold='never prompt') for i in range(4)])
    return ManifestInputs(path, sha, serializer or Serializer(), task='normbank', split='train',
                          pins=PINS, capacity=capacity), path


def test_lazy_bounded_schema_and_mutation(tmp_path):
    serializer = Serializer()
    data, path = bank(tmp_path, serializer)
    assert serializer.calls == 0 and list(data) == ['0', '1', '2', '3']
    assert data.targets['0'] == (.2,.3,.5)
    with pytest.raises(TypeError):
        data['no'] = 3
    first = data['0']
    for key in ('1', '2', '3'):
        data[key]
        assert len(data._cache) <= 2
    assert data['0'] is not first and serializer.calls == 5
    data['0'].model_inputs['input_ids'][0,0] = 9
    with pytest.raises(ValueError, match='serialized input changed'):
        data['0']


def test_manifest_change_and_serializer_drift(tmp_path):
    data, path = bank(tmp_path, capacity=1)
    data['0']
    data['1']
    original = data._serializer.normbank
    def changed(*args):
        item = original(*args)
        item.answer_token_ids[0] = 77
        return item
    data._serializer.normbank = changed
    with pytest.raises(ValueError, match='serializer changed'):
        data['0']
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='manifest changed'):
        data['1']


def test_byte_fingerprint_dtype_shape_and_values():
    item = Serializer().normbank('x', 'home', 'Run', '')
    expected = fingerprint(item)
    assert expected == fingerprint(deepcopy(item))
    item.model_inputs['input_ids'] = item.model_inputs['input_ids'].int()
    assert fingerprint(item) != expected


def test_image_byte_and_rgb_identity(tmp_path):
    from PIL import Image
    from grounded_norm_sft.data.images import rgb_hash_of_image
    image = Image.new('RGB', (4,4), 'red')
    path = tmp_path / 'image.png'
    image.save(path)
    manifest = tmp_path / 'lens.jsonl'
    sha = write_once_jsonl(manifest, [dict(example_id='x', image=path.name, action='Run',
        rgb_sha256=rgb_hash_of_image(image), image_file_sha256s=[sha256_file(path)],
        split='train', vote_probs=[0,0,1], unique_mode=2, group_id='g')])
    class Lens:
        def serialization_policy(self):
            return {'fixture': 'lens_v1'}
        def normlens(self, key, action, image, *, text_only):
            item = Serializer().normbank(key, action, '', '')
            item.task = 'normlens'
            return item
    data = ManifestInputs(manifest, sha, Lens(), task='normlens', split='train', pins=PINS, image_dir=tmp_path)
    data['x']
    path.write_bytes(path.read_bytes() + b'corrupt')
    with pytest.raises(ValueError, match='raw image changed'):
        data['x']


def test_streamed_native_update_and_resume(setup, tmp_path):
    from test_interventions_trainer import fixture
    from grounded_norm_sft.interventions.trainer import HybridTrainer
    from grounded_norm_sft.runtime.lora import expected_counts
    from PIL import Image
    from grounded_norm_sft.data.images import rgb_hash_of_image
    eager = fixture(setup, tmp_path / 'eager')
    def streamed(where, policy_version=1):
        initial = fixture(setup, where)
        image = Image.new('RGB', (4,4), 'red')
        where.mkdir(exist_ok=True)
        image.save(where / 'image.png')
        nl_path = where / 'nl.jsonl'
        nl_sha = write_once_jsonl(nl_path, [dict(example_id='sample', image='image.png', action='Run',
            rgb_sha256=rgb_hash_of_image(image), split='train', vote_probs=[.2,.3,.5], unique_mode=2, group_id='g')])
        nb_path = where / 'nb.jsonl'
        nb_sha = write_once_jsonl(nb_path, [dict(example_id='bank', setting='home', behavior='Run',
            constraints='', split='train', label_probs=[.3,.3,.4])])
        class Exact:
            def serialization_policy(self):
                return {'fixture': 'exact_tiny_native_v1', 'policy_version': policy_version}
            def normlens(self, *args, **kwargs):
                return deepcopy(initial.nl_in['sample'])
            def normbank(self, *args, **kwargs):
                return deepcopy(initial.nb_in['bank'])
        nl = ManifestInputs(nl_path, nl_sha, Exact(), task='normlens', split='train', pins=initial.identity['pins'], image_dir=where)
        nb = ManifestInputs(nb_path, nb_sha, Exact(), task='normbank', split='train', pins=initial.identity['pins'])
        import json
        from grounded_norm_sft.interventions.cache import digest, write_record
        record = json.loads(next((where / 'cache').glob('*.json')).read_bytes())
        record['payload']['provenance']['image_sha256'] = nl.image_sha256['sample']
        record['sha256'] = digest(record['payload'])
        support_path = write_record(where / 'stream_cache', record)
        t = HybridTrainer(initial.model, initial.schedule, nl, nl.targets, nb, nb.targets,
            cache_paths={'sample': support_path},
            pins=initial.identity['pins'], image_sha256=nl.image_sha256, alignment_ids=initial.forward.alignment_ids,
            protocol_identity=initial.identity['protocol'], expected_lora_total=expected_counts(initial.model.config.text_config.to_dict())['total'])
        assert not nl._cache and not nb._cache
        kwargs = dict(cache_paths={'sample': support_path}, pins=initial.identity['pins'],
            image_sha256=nl.image_sha256, alignment_ids=initial.forward.alignment_ids,
            protocol_identity=initial.identity['protocol'], expected_lora_total=expected_counts(initial.model.config.text_config.to_dict())['total'])
        with pytest.raises(ValueError, match='targets differ'):
            HybridTrainer(initial.model, initial.schedule, nl, {'sample': [1,0,0]}, nb, nb.targets, **kwargs)
        with pytest.raises(ValueError, match='serializer pins differ'):
            HybridTrainer(initial.model, initial.schedule, nl, nl.targets, nb, nb.targets,
                          **dict(kwargs, pins=dict(kwargs['pins'], template_sha256='f'*64)))
        with pytest.raises(ValueError, match='image identities differ'):
            HybridTrainer(initial.model, initial.schedule, nl, nl.targets, nb, nb.targets,
                          **dict(kwargs, image_sha256={'sample': 'f'*64}))
        return t
    full = streamed(tmp_path / 'full')
    for u in range(2):
        eager.run_update(u)
        full.run_update(u)
    for (_, p), (_, q) in zip(eager.named_params, full.named_params):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    first = streamed(tmp_path / 'first')
    run = first.training_run(tmp_path / 'run', lambda e,c: {'cond_nll':1.})
    run.open(False)
    run.run(max_updates=1)
    different = streamed(tmp_path / 'different', policy_version=2)
    with pytest.raises(Exception, match='identity differs'):
        different.training_run(tmp_path / 'run', lambda e,c: {'cond_nll':1.}).open(True)
    fresh = streamed(tmp_path / 'fresh')
    resumed = fresh.training_run(tmp_path / 'run', lambda e,c: {'cond_nll':1.})
    resumed.open(True)
    assert resumed.run()['status'] == 'complete'
    for (_, p), (_, q) in zip(full.named_params, fresh.named_params):
        torch.testing.assert_close(p, q, rtol=0, atol=0)

    support_path = fresh.records._paths['sample']
    support_path.write_bytes(support_path.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='support cache changed'):
        fresh.records['sample']


def test_policy_change_changes_resume_identity_and_live_access(tmp_path):
    data, path = bank(tmp_path)
    serializer = Serializer()
    serializer.max_tokens = 11
    changed = ManifestInputs(path, sha256_file(path), serializer, task='normbank', split='train', pins=PINS)
    assert changed.identity != data.identity
    assert not data._cache and not changed._cache
    data._serializer.max_tokens = 11
    with pytest.raises(ValueError, match='serializer policy changed'):
        data['0']


def test_native_policy_binds_runtime_preprocessing():
    from types import SimpleNamespace
    from grounded_norm_sft.serializer import Serializer as NativeSerializer, DEFAULT_MARKERS
    from grounded_norm_sft.interventions.data import serializer_policy
    class ImagePolicy:
        size = {'shortest_edge': 64, 'longest_edge': 256}
        def to_dict(self):
            return dict(size=dict(self.size), do_rescale=True, rescale_factor=1/255)
    serializer = NativeSerializer.__new__(NativeSerializer)
    serializer.max_tokens, serializer.visual_range, serializer.markers = 100, (64,256), DEFAULT_MARKERS
    serializer.image_token, serializer.merge_size = '<image>', 2
    serializer.image_token_id, serializer.vision_start_id, serializer.vision_end_id = 1, 2, 3
    serializer.tokenizer = SimpleNamespace(init_kwargs={'name_or_path':'/original'}, special_tokens_map={})
    serializer.processor = SimpleNamespace(image_processor=ImagePolicy(), chat_template='template')
    first = serializer_policy(serializer)
    serializer.tokenizer.init_kwargs['name_or_path'] = '/relocated'
    assert serializer_policy(serializer) == first
    serializer.processor.image_processor.size = {'shortest_edge':32,'longest_edge':128}
    assert serializer_policy(serializer) != first
    serializer.processor.image_processor.size = {'shortest_edge':64,'longest_edge':256}
    serializer.max_tokens = 101
    assert serializer_policy(serializer) != first
