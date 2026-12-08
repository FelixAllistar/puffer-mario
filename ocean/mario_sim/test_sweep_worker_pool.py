"""Pool-sweep checks for sweep_worker.py (reports/mario_sim/pool_20261119/SWEEP_SPEC.md part D).

Pure Python with fake panel summaries; runs no binaries: python3 ocean/mario_sim/test_sweep_worker_pool.py
"""
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('mario_sweep_worker', Path(__file__).with_name('sweep_worker.py'))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

BASE = {'sweep.eval_level_episodes': '32', 'sweep.eval_fpg_episodes': '16'}
POOL = BASE | {'env.mode': 'game', 'game.pool': '1'}
LEVELS = [f'level_{s//4+1}_{s%4+1}' for s in range(32)]


def fake_panels(settings, clears):
    """clears(name, episodes) -> successes; continuing-game panels report progress 0.25."""
    return {name: {'episodes_requested': episodes, 'rom_successes': clears(name, episodes),
                   'mean_progress_fraction': .25}
            for name, episodes, selector, depth, objective, first in worker.evaluation_panels(settings)}


def old_score(panels):
    """The version 2 formula, written out independently of the worker."""
    level = sum(panels[n]['rom_successes'] for n in LEVELS) / sum(panels[n]['episodes_requested'] for n in LEVELS)
    fpg = [panels[f'fpg_{d}']['rom_successes'] / panels[f'fpg_{d}']['episodes_requested']
           for d in worker.FPG_DEPTHS]
    games = [panels[f'game_{f:02d}'] for f in range(0, 32, 4)]
    progress = sum(g['mean_progress_fraction'] * g['episodes_requested'] for g in games) \
               / sum(g['episodes_requested'] for g in games)
    return .50*level + .25*progress + .25*sum(fpg)/len(fpg)


class PoolSweepWorkerTests(unittest.TestCase):
    def test_pool_detection(self):
        self.assertTrue(worker.is_pool(POOL))
        self.assertTrue(worker.is_pool(POOL | {'game.pool': '1.0'}))
        self.assertFalse(worker.is_pool(BASE))                                  # keys absent: not pool
        self.assertFalse(worker.is_pool(POOL | {'game.pool': '0'}))
        self.assertFalse(worker.is_pool(POOL | {'env.mode': 'mixed'}))
        self.assertFalse(worker.is_pool(POOL | {'env.mode': 'fpg'}))
        self.assertFalse(worker.is_pool({'env.mode': 'game'}))
        self.assertEqual(worker.score_version(POOL), 3)
        self.assertEqual(worker.score_version(BASE), 2)
        self.assertEqual(worker.score_version(POOL | {'game.pool': '0'}), 2)

    def test_pool_panels_are_the_32_levels_only(self):
        # sweep.eval_fpg_episodes is not needed (or read) for a pool trial.
        panels = worker.evaluation_panels({k: v for k, v in POOL.items() if k != 'sweep.eval_fpg_episodes'})
        self.assertEqual([p[0] for p in panels], LEVELS)
        self.assertTrue(all(p[1] == 32 and p[4] == 'clear' and p[3] == 0 and p[5] == 0 for p in panels))
        self.assertEqual({p[2] for p in panels}, {f'level:{w}-{l}' for w in range(1, 9) for l in range(1, 5)})

    def test_non_pool_panels_unchanged(self):
        for settings in (BASE, POOL | {'game.pool': '0'}, POOL | {'env.mode': 'mixed'}):
            panels = worker.evaluation_panels(settings)
            self.assertEqual(len(panels), 58)
            self.assertEqual([p[0] for p in panels[:32]], LEVELS)
            self.assertEqual([p[0] for p in panels[32:49]], [f'fpg_{d}' for d in worker.FPG_DEPTHS])
            self.assertEqual(panels[49], ('new_game_1_1', 32, 'new-game', 0, 'clear', 0))
            self.assertEqual([(p[0], p[1], p[5]) for p in panels[50:]],
                             [(f'game_{f:02d}', 4, f) for f in range(0, 32, 4)])

    def test_pool_score_is_level_clear_rate(self):
        # Level k (0..31) clears k of its 32 attempts: 496 / 1024.
        panels = fake_panels(POOL, lambda name, n: LEVELS.index(name))
        result = worker.score_panels(panels, pool=True)
        self.assertAlmostEqual(result['score'], 496/1024)
        self.assertEqual(result['level_clear_rate'], result['score'])
        self.assertEqual(result['score_version'], 3)
        for key in ('game_progress_rate', 'fpg_clear_rate', 'fpg_long_clear_rate', 'legacy_clear_only_score'):
            self.assertEqual(result[key], 0)
        self.assertIn('level', result['objective'])
        self.assertEqual(worker.score_panels(fake_panels(POOL, lambda name, n: n), pool=True)['score'], 1)
        self.assertEqual(worker.score_panels(fake_panels(POOL, lambda name, n: 0), pool=True)['score'], 0)
        bad = fake_panels(POOL, lambda name, n: 0)
        bad['level_1_1']['rom_successes'] = 2000
        with self.assertRaises(ValueError):
            worker.score_panels(bad, pool=True)

    def test_non_pool_score_is_the_old_formula(self):
        clears = lambda name, n: (LEVELS.index(name) % 5 if name in LEVELS
                                  else n // 2 if name.startswith('fpg_') else 1)
        panels = fake_panels(BASE, clears)
        result = worker.score_panels(panels)
        self.assertEqual(result['score_version'], 2)
        self.assertAlmostEqual(result['score'], old_score(panels))
        self.assertAlmostEqual(result['game_progress_rate'], .25)
        self.assertAlmostEqual(result['fpg_clear_rate'], .5)
        self.assertAlmostEqual(result['legacy_clear_only_score'], .75*result['level_clear_rate'] + .25*.5)
        self.assertEqual(worker.score_panels(panels, pool=False), result)

    def test_pool_pruning_removes_teacher_sidecars(self):
        suffixes = ('', '.curriculum', '.curriculum.json', '.practice', '.teacher')
        for teacher in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                checkpoints = [root/f'{i:016d}.bin' for i in range(5)]
                for checkpoint in checkpoints:
                    for suffix in suffixes:
                        Path(str(checkpoint)+suffix).touch()
                worker.prune_checkpoints(root, {checkpoints[1]}, teacher)
                self.assertEqual(set(root.glob('*.bin')), {checkpoints[1], checkpoints[3], checkpoints[4]})
                for checkpoint in (checkpoints[0], checkpoints[2]):
                    for suffix in suffixes[1:4]:
                        self.assertFalse(Path(str(checkpoint)+suffix).exists())
                    # Non-pool pruning keeps its old behaviour (it never touched .teacher).
                    self.assertEqual(Path(str(checkpoint)+'.teacher').exists(), not teacher)
                for checkpoint in (checkpoints[1], checkpoints[3], checkpoints[4]):
                    self.assertTrue(all(Path(str(checkpoint)+suffix).exists() for suffix in suffixes))


if __name__ == '__main__':
    unittest.main(verbosity=2)
