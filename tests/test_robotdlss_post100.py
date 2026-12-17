import copy
import json
from pathlib import Path
import tempfile
import unittest

from robotdlss_eval_followup.comparison import compare, world_metrics, write_tables
from robotdlss_eval_followup.followup import QUANTIZATION_FLOOR, completed_eval, next_alpha
from scripts.run_robotdlss_alpha_policyseed import EXPECTED_RUNTIME


def fixtures():
    cfg=dict(output_dir='raw',robotdlss={'enabled':False},prefix_length=0,
        num_worlds=100,world_indices=None,deterministic_inference=True,fast_inference=False,
        parallel_worlds=0,rtc=True,policy_seed=1412186067,seed=20260511,
        num_chunks=236,execute_chunk_dim=15)
    worlds=[dict(world_index=i,world_seed=cfg['seed']+i,randomization={'objects':[i]},
        success=True,reward=1.,max_reward=1.,steps=1000+i,wall_s=20.,
        chunk_metrics=[{'chunk':0,'reward':0.},{'chunk':1,'reward':1/3}]) for i in range(100)]
    raw=dict(config=cfg,checkpoint='/data/model/100000.pt',worlds=worlds,
             resolved_physics=dict(physics_dt=.002,control_decimation=17))
    dlss=copy.deepcopy(raw);dlss['config'].update(output_dir='dlss',robotdlss={'enabled':True})
    return raw,dlss


class FullPairTest(unittest.TestCase):
    def test_times_separate_failures_and_use_the_same_successful_pairs(self):
        raw,dlss=fixtures()
        raw['worlds'][1].update(success=False,reward=0.,max_reward=0.,steps=3540)
        dlss['worlds'][2].update(success=False,reward=0.,max_reward=1/3,steps=3540)
        dlss['worlds'][3]['steps']+=10
        r=compare(raw,dlss)
        self.assertEqual(r['raw']['successes'],99)
        self.assertEqual(r['robotdlss']['successes'],99)
        self.assertEqual(r['paired_both_success']['worlds'],98)
        self.assertIsNone(r['rows'][2]['robotdlss']['completion_seconds'])
        self.assertAlmostEqual(r['rows'][2]['robotdlss']['completion_or_timeout_seconds'],120.36)
        self.assertAlmostEqual(r['paired_both_success']['mean_robotdlss_minus_raw_seconds'],.34/98)
        self.assertEqual([x['world'] for x in r['regressions']],[2])
        self.assertEqual([x['world'] for x in r['improvements']],[1])

    def test_pairing_rejects_missing_duplicate_resampled_or_changed_worlds(self):
        raw,dlss=fixtures()
        for mode in ('missing','duplicate','seed','scene','checkpoint','policy_seed','physics'):
            broken=copy.deepcopy(dlss)
            if mode=='missing':broken['worlds'].pop()
            if mode=='duplicate':broken['worlds'][1]['world_index']=0
            if mode=='seed':broken['worlds'][0]['world_seed']+=1
            if mode=='scene':broken['worlds'][0]['randomization']={'objects':[]}
            if mode=='checkpoint':broken['checkpoint']='different'
            if mode=='policy_seed':broken['config']['policy_seed']=7
            if mode=='physics':broken['resolved_physics']['physics_dt']=.001
            with self.subTest(mode=mode),self.assertRaises(AssertionError):compare(raw,broken)

    def test_selection_prefers_low_progress_then_fast_original_success(self):
        raw,dlss=fixtures()
        for i,peak,average in ((2,1/3,.1),(4,0.,0.),(5,0.,0.)):
            dlss['worlds'][i].update(success=False,reward=0.,max_reward=peak,steps=3540,
                                   chunk_metrics=[{'reward':average}])
        raw['worlds'][5]['steps']=500
        r=compare(raw,dlss)
        self.assertEqual([v['world'] for v in r['regressions']],[5,4,2])
        self.assertEqual(r['selection']['world'],5)

    def test_no_regression_is_not_turned_into_a_fake_candidate(self):
        raw,dlss=fixtures();r=compare(raw,dlss)
        self.assertIsNone(r['selection'])
        self.assertEqual(r['regressions'],[])

    def test_early_error_is_not_counted_as_policy_timeout(self):
        raw,_=fixtures();w=raw['worlds'][0]
        w.update(success=False,steps=200)
        with self.assertRaises(AssertionError):world_metrics(w,.034,3540)

    def test_csv_keeps_failures_completion_time_empty(self):
        raw,dlss=fixtures();dlss['worlds'][0].update(success=False,steps=3540)
        with tempfile.TemporaryDirectory() as tmp:
            write_tables(tmp,compare(raw,dlss))
            import csv
            with (Path(tmp)/'raw_success_robotdlss_failure.csv').open() as f:
                row=next(csv.DictReader(f))
            self.assertEqual(row['robotdlss_completion_seconds'],'')
            self.assertAlmostEqual(float(row['robotdlss_completion_or_timeout_seconds']),120.36)


class CompletionBarrierTest(unittest.TestCase):
    def test_only_successful_audited_full_eval_opens_the_barrier(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'eval/run').mkdir(parents=True)
            self.assertIsNone(completed_eval(root))
            (root/'full100.exit_code').write_text('')
            self.assertIsNone(completed_eval(root))
            (root/'full100.exit_code').write_text('1')
            with self.assertRaises(AssertionError):completed_eval(root)
            (root/'full100.exit_code').write_text('0')
            audit=dict(worlds=99,scenes_checked=99,config_matches=True,memory_reset_each_world=True,
                       memory_continuous=True,policy_runtime=EXPECTED_RUNTIME)
            (root/'eval/final_audit.json').write_text(json.dumps(audit))
            with self.assertRaises(AssertionError):completed_eval(root)
            audit.update(worlds=100,scenes_checked=100,memory_continuous=False)
            (root/'eval/final_audit.json').write_text(json.dumps(audit))
            with self.assertRaises(AssertionError):completed_eval(root)
            audit['memory_continuous']=True
            (root/'eval/final_audit.json').write_text(json.dumps(audit))
            (root/'eval/run/summary.json').write_text('{"worlds":[]}')
            with self.assertRaises(AssertionError):completed_eval(root)
            summary={'worlds':[{'world_index':i} for i in range(100)]}
            (root/'eval/run/summary.json').write_text(json.dumps(summary))
            self.assertEqual(completed_eval(root),summary)

    def test_refinement_does_not_repeat_quantized_identity_input(self):
        measured=[dict(alpha=0.,success=False),dict(alpha=.0025,success=True),dict(alpha=1.,success=True)]
        a=next_alpha(measured)
        self.assertGreater(a,QUANTIZATION_FLOOR)
        self.assertLess(a,.0025)
        measured.append(dict(alpha=a,success=False))
        self.assertGreater(next_alpha(measured),a)


if __name__=='__main__':unittest.main()
