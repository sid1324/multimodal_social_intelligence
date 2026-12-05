import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from train_aws_continue import measured_seconds, run_command

class Tests(unittest.TestCase):
    def test_measured_three_arm_budget(self):
        profile={'arms':{a:{'max_update_seconds':2,'full_dev_seconds':10,'load_seconds':20}
                         for a in ['B1','H-T','H-R']}}
        self.assertEqual(measured_seconds(profile),1.25*(3*261*2+11*10+3*20))

    def test_failure_preserves_receipts(self):
        with tempfile.TemporaryDirectory() as tmp, patch('train_aws_continue.remaining',return_value=1000):
            root=Path(tmp)
            with self.assertRaisesRegex(RuntimeError,'failed'):
                run_command([sys.executable,'-c','raise SystemExit(7)'],'failure',root,60)
            self.assertEqual(json.loads((root/'failure.exit.json').read_text())['returncode'],7)
            self.assertTrue((root/'failure.command.json').is_file())

if __name__=='__main__':unittest.main()
