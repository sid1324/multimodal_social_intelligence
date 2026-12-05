import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import stage_retention_contract as c

class StageContractTest(unittest.TestCase):
    def test_final_and_reconstructed_identity_and_tamper(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); original=root/'original'; replay=root/'replay'
            original.mkdir(); replay.mkdir()
            (original/'run.json').write_text(json.dumps(dict(status='complete',mode='train',next_update=750,arm='curriculum',seed=43)))
            (original/'checkpoint.pt').write_bytes(b'final')
            (replay/'checkpoint.pt').write_bytes(b'reconstructed')
            receipt=dict(status='reconstructed_scalar_agreement',next_update=528,scope='seed43_only_reconstructed_stage_diagnostic',source_checkpoint_sha256=c.SOURCE_SHA,replay_script_sha256=c.REPLAY_SHA,scalar_match_is_not_original_tensor_identity=True,checkpoint_sha256=c.sha(replay/'checkpoint.pt'))
            with patch.object(c,'FINAL_SHA',c.sha(original/'checkpoint.pt')):
                self.assertEqual(c.checkpoint_for(original)[1],750)
                for key,value in [('next_update',521),('status','native_checkpoint_acceptance_passed'),('source_checkpoint_sha256','wrong'),('replay_script_sha256','wrong')]:
                    (replay/'replay.json').write_text(json.dumps({**receipt,key:value}))
                    with self.assertRaises(ValueError):c.checkpoint_for(original,replay)
                (replay/'replay.json').write_text(json.dumps(receipt))
                self.assertEqual(c.checkpoint_for(original,replay)[1],528)
                (replay/'checkpoint.pt').write_bytes(b'tampered')
                with self.assertRaises(ValueError):c.checkpoint_for(original,replay)

if __name__=='__main__':unittest.main()
