"""Strict seed43 reconstructed528 versus original750 diagnostic provenance."""
import hashlib
import json

SOURCE_SHA = '05a98270843d4504d4d22f020faacddeeb58923ae441d0038db9288e40996436'
REPLAY_SHA = 'ee1ad4f089476e4ac4550ab5ce416ca15d8c76365a2b71c988c6a7d86e8a6fc1'
FINAL_SHA = 'd56c3a2a9f4a2ed0263181f9364d034abec9ccbbf8a151c0b642e8f21a48d754'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def checkpoint_for(original_dir, replay_dir=None):
    run = json.loads((original_dir/'run.json').read_text())
    if (run['status'], run['mode'], run['next_update'], run['arm'], run['seed']) != ('complete','train',750,'curriculum',43):
        raise ValueError('Only original complete curriculum43 is permitted')
    if sha(original_dir/'checkpoint.pt') != FINAL_SHA:
        raise ValueError('Original final checkpoint changed')
    if replay_dir is None:
        return original_dir/'checkpoint.pt', 750, {'stage':'original_final750'}
    receipt = json.loads((replay_dir/'replay.json').read_text())
    expected = dict(status='reconstructed_scalar_agreement',next_update=528,
        scope='seed43_only_reconstructed_stage_diagnostic',source_checkpoint_sha256=SOURCE_SHA,
        replay_script_sha256=REPLAY_SHA,scalar_match_is_not_original_tensor_identity=True)
    if any(receipt.get(k) != v for k,v in expected.items()):
        raise ValueError('Verified reconstructed528 receipt required; acceptance521 is not a stage')
    checkpoint = replay_dir/'checkpoint.pt'
    if sha(checkpoint) != receipt['checkpoint_sha256']:
        raise ValueError('Reconstructed checkpoint changed')
    return checkpoint, 528, dict(stage='reconstructed528',replay_receipt_sha256=sha(replay_dir/'replay.json'),
        source_checkpoint_sha256=SOURCE_SHA,original_tensor_identity_proven=False)
