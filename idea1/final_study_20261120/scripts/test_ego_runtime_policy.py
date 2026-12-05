import unittest
from pathlib import Path

from collect_h1_results import (NCSA_PROFILE, COLAB_PROFILE, match_runtime,
                                validate_seed43_profiles, cell_path)


class RuntimePolicyTests(unittest.TestCase):
    def identity(self, profile):
        return dict(protocol='fixed', cohort='full400', cohort_sha256='cohort',
                    media_sha256='media', script_sha256='code', profile_sha256=profile)

    def test_default_accepts_one_profile_and_rejects_mixed_profiles(self):
        reference = match_runtime(self.identity(NCSA_PROFILE), 17, None)
        match_runtime(self.identity(NCSA_PROFILE), 29, reference)
        with self.assertRaises(ValueError):
            match_runtime(self.identity(COLAB_PROFILE), 43, reference)

    def test_declared_three_pairs_accepted(self):
        reference = None
        for seed in (17, 29, 43):
            for arm in ('curriculum', 'mixture'):
                profile = COLAB_PROFILE if seed == 43 else NCSA_PROFILE
                reference = match_runtime(self.identity(profile), seed, reference, True)

    def test_same_seed_other_profile_rejected(self):
        reference = match_runtime(self.identity(COLAB_PROFILE), 43, None, True)
        with self.assertRaises(ValueError):
            match_runtime(self.identity(NCSA_PROFILE), 43, reference, True)

    def test_other_seed_cannot_move_to_colab(self):
        for seed in (17, 29):
            with self.assertRaises(ValueError):
                match_runtime(self.identity(COLAB_PROFILE), seed, None, True)

    def test_common_media_and_code_still_required(self):
        reference = match_runtime(self.identity(NCSA_PROFILE), 17, None, True)
        for key in ('media_sha256', 'script_sha256', 'cohort_sha256'):
            changed = self.identity(COLAB_PROFILE)
            changed[key] = 'changed'
            with self.assertRaises(ValueError):
                match_runtime(changed, 43, reference, True)

    def test_unknown_profile_and_seed_rejected(self):
        with self.assertRaises(ValueError):
            match_runtime(self.identity('unapproved'), 43, None, True)
        with self.assertRaises(ValueError):
            match_runtime(self.identity(NCSA_PROFILE), 99, None, True)

    def test_seed29_43_policy_requires_exact_profile_for_each_seed(self):
        reference = None
        for seed in (17, 29, 43):
            correct = NCSA_PROFILE if seed == 17 else COLAB_PROFILE
            wrong = COLAB_PROFILE if seed == 17 else NCSA_PROFILE
            for arm in ('curriculum', 'mixture'):
                reference = match_runtime(self.identity(correct), seed, reference, False, True)
                with self.assertRaises(ValueError):
                    match_runtime(self.identity(wrong), seed, reference, False, True)
                expected = 'delta' if seed == 17 else 'colab'
                self.assertEqual(cell_path(Path('/example'), arm, seed, False, True),
                                 Path('/example')/f'{expected}_ego_{arm}_{seed}_v1')
        changed = self.identity(COLAB_PROFILE)
        changed['media_sha256'] = 'changed'
        with self.assertRaises(ValueError):
            match_runtime(changed, 29, reference, False, True)
        with self.assertRaises(ValueError):
            match_runtime(self.identity(COLAB_PROFILE), 99, reference, False, True)

    def test_recorded_profiles_differ_only_in_driver(self):
        validate_seed43_profiles()

    def test_only_seed43_paths_change_under_explicit_flag(self):
        root = Path('/example')
        self.assertEqual(cell_path(root, 'mixture', 43), root/'delta_ego_mixture_43_v1')
        self.assertEqual(cell_path(root, 'mixture', 43, True), root/'colab_ego_mixture_43_v1')
        self.assertEqual(cell_path(root, 'curriculum', 17, True), root/'delta_ego_curriculum_17_v1')


if __name__ == '__main__':
    unittest.main()
