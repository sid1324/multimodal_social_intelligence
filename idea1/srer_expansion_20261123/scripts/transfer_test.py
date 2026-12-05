"""CPU contract checks only; not model/runtime acceptance."""
import math
import unittest
from transfer_score import score
from transfer_pair import admit, admit_lock
from transfer_statistics import compare
from paired_statistics import compare as previous_compare


class TransferScorerTests(unittest.TestCase):
    def test_sensible_native_one_based_and_invalid(self):
        gold=[{'id':'x','group_id':'g','sensible_idx':[0,2]}]
        for raw,expected in [('[1, 3]',1.0),('[1]',.5),('A',0.0),('[0, 2]',0.0)]:
            out=score('egonormia',gold,[{'id':'x','generation':{'raw':raw}}])
            self.assertEqual(out[0]['score'],expected)

    def test_valid_empty_is_distinct_from_parse_failure(self):
        gold=[{'id':'x','group_id':'g','sensible_idx':[]}]
        self.assertEqual(score('egonormia',gold,[{'id':'x','generation':{'raw':'[]'}}])[0]['score'],1)
        self.assertEqual(score('egonormia',gold,[{'id':'x','generation':{'raw':'unparseable'}}])[0]['score'],0)

    def test_binary_nll(self):
        gold=[{'id':'x','group_id':'g','label':1}]
        out=score('videonorms',gold,[{'id':'x','log_probs':[math.log(.25),math.log(.75)]}])
        self.assertAlmostEqual(out[0]['score'],-math.log(.75))
        self.assertEqual(out[0]['accuracy'],1)

    def test_missing_duplicate_and_nonfinite_refused(self):
        gold=[{'id':'x','group_id':'g','label':0}]
        for predictions in ([],[{'id':'x','log_probs':[0,0]}],
                            [{'id':'x','log_probs':[float('nan'),0]}],
                            [{'id':'x','log_probs':[-1,-1]},{'id':'x','log_probs':[-1,-1]}]):
            with self.assertRaises(ValueError): score('videonorms',gold,predictions)

    def test_pair_admission_rejects_tier_and_initialization_mismatch(self):
        fields=('port_pins_sha256','port_source_sha256','native_acceptance_sha256',
                'input_acceptance_sha256','input_contract_sha256','matched_profile_sha256',
                'operator_plan_sha256','checkpoint_reduction','adapter_init')
        baseline=dict(arm='B1',dataset='videonorms',seed=17,inputs_sha256='i',acceptance_sha256='a',
                      code_sha256='c',source_sha256={'file':'sha'},matched_training={k:'same' for k in fields})
        target={**baseline,'arm':'H-T'}
        self.assertEqual(admit(baseline,target)['seed'],17)
        self.assertEqual(admit({**baseline,'arm':'H-R'},target,'H-R')['seed'],17)
        for field in ('port_pins_sha256','adapter_init','matched_profile_sha256'):
            wrong={**target,'matched_training':{**target['matched_training'],field:'different'}}
            with self.assertRaises(ValueError): admit(baseline,wrong)
        with self.assertRaises(ValueError): admit(baseline,{**target,'inputs_sha256':'different'})

    def test_four_test_family_and_registered_cohort_enforced(self):
        lock={'primary_tests':[['videonorms','B1'],['videonorms','H-R'],
                               ['egonormia','B1'],['egonormia','H-R']],
              'family_size':4,'cohorts':{'videonorms':{'files':{
                  'inputs':{'sha256':'i'},'gold':{'sha256':'g'}}}}}
        self.assertIn('files',admit_lock(lock,'videonorms','H-R','i','g'))
        with self.assertRaises(ValueError): admit_lock({**lock,'family_size':2},'videonorms','B1','i','g')
        with self.assertRaises(ValueError): admit_lock(lock,'videonorms','B1','changed','g')

    def test_four_test_intervals_preserve_paired_sampling(self):
        cohort=[{'id':str(i),'group_id':str(i//2)} for i in range(12)]
        target=[{'id':str(i),'score':float(i%5)} for i in range(12)]
        baseline=[{'id':str(i),'score':float(i%2)} for i in range(12)]
        old=previous_compare(cohort,target,baseline,reps=2000)
        new=compare(cohort,target,baseline,reps=2000)
        for key in ('difference_target_minus_baseline','ci95','leave_one_group_out_point_range'):
            self.assertEqual(old[key],new[key])
        self.assertEqual(new['family_size'],4)
        self.assertEqual(new['per_test_alpha'],.0125)
        wide=new['ci98_75_bonferroni_four_tests']
        narrow=old['ci97_5_bonferroni_two_endpoints']
        self.assertLessEqual(wide[0],narrow[0])
        self.assertGreaterEqual(wide[1],narrow[1])
        self.assertNotIn('ci97_5_bonferroni_two_endpoints',new)


if __name__=='__main__':
    unittest.main()
