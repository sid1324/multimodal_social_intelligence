import json
from pathlib import Path
import tempfile
import unittest
import delta_h200_secondary_dispatch as dispatch


class Gates(unittest.TestCase):
    def fixture(self, root, status='activated'):
        (root/'audit').mkdir()
        profile = root/'audit/h1-profile-24347871.json'
        profile.write_text('{}')
        policy = dict(status=status, policy='h1_secondary_all7_h200_v1', task_indices=list(range(14)),
                      required_files={'audit/h1-profile-24347871.json': dispatch.sha(profile)})
        (root/'audit/h200_secondary_policy.json').write_text(json.dumps(policy))
        return profile

    def test_unactivated_policy_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root, 'candidate')
            with self.assertRaisesRegex(ValueError, 'not activated'):
                dispatch.build_command(0, root, dispatch.STOP-10000, dispatch.STOP)

    def test_changed_profile_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root).write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'file changed'):
                dispatch.build_command(0, root, dispatch.STOP-10000, dispatch.STOP)

    def test_late_or_short_reservation_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            for now, end in [(dispatch.STOP-599, dispatch.STOP+5000), (dispatch.STOP-5000, dispatch.STOP-4500)]:
                with self.assertRaisesRegex(ValueError, 'Insufficient'):
                    dispatch.build_command(0, root, now, end)

    def test_all_tasks_are_unique_and_base_is_isolated(self):
        specs = [dispatch.task_spec(i) for i in range(14)]
        self.assertEqual(len({s[3] for s in specs}), 14)
        self.assertEqual({(a, s) for _, a, s, _ in specs}, set(dispatch.CELLS))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            command = dispatch.build_command(0, root, dispatch.STOP-10000, dispatch.STOP)
            self.assertIn(str(root/'runs/h200_secondary_v1/delta_videonorms_base_v1'), command)
            self.assertNotIn('--adapter-run', command)
        for invalid in [-1, 14]:
            with self.assertRaises(ValueError): dispatch.task_spec(invalid)


if __name__ == '__main__':
    unittest.main()
