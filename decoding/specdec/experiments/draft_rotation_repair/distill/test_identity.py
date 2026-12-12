"""Verify the identity control changes only initialization and remains trainable."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "src")]

import torch

from distill import identity, run, test_distill as fixtures
from distill.runtime import DistillRuntime, TrainableCorrections, train_window
from paper.run import write
from projections import fit_projections


class IdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = torch.arange(384)[None].remainder(32)
        state = fit_projections(DistillRuntime(fixtures.tiny_model()), cls.ids, 4,
                                cap_norm=False, ridge_fraction=0,
                                names_to_fit=run.initialization_configuration(fixtures.args_for('.'))['projections'])
        cls.source = {"projections": {n: tuple(t.half() for t in pair)
                                     for n, pair in state["projections"].items()}}

    def test_identity_matches_uncorrected_draft_and_can_learn(self):
        initial = identity.identity_state(self.source)
        for name, (b, o) in initial['projections'].items():
            torch.testing.assert_close(b, self.source['projections'][name][0], rtol=0, atol=0)
            self.assertNotEqual(b.data_ptr(), self.source['projections'][name][0].data_ptr())
            torch.testing.assert_close(o, torch.eye(o.shape[-1]).half().expand_as(o), rtol=0, atol=0)
        rt = DistillRuntime(fixtures.tiny_model())
        rt.use_rotations = False
        baseline = rt.forward(self.ids)
        rt.install(initial)
        rt.use_rotations = True
        corrected = rt.forward(self.ids)
        for name in ('p', 'q'):
            torch.testing.assert_close(corrected[name], baseline[name], rtol=0, atol=0)
        rt.trainable = TrainableCorrections(initial, 'cpu')
        dynamic = rt.forward(self.ids)
        torch.testing.assert_close(dynamic['q'], baseline['q'], rtol=0, atol=0)
        frozen = [(p, p.clone()) for p in list(rt.model.parameters()) + list(rt.draft_layers.parameters())]
        opt = torch.optim.Adam(rt.trainable.parameters(), lr=1.5e-4, betas=(0.9, 0.99))
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            train_window(rt, self.ids)
            for name, p in rt.trainable.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
                if name.endswith('basis') and step == 0:
                    self.assertEqual(p.grad.norm().item(), 0)
                else:
                    self.assertGreater(p.grad.norm().item(), 0, name)
                p.grad.div_(128)
            torch.nn.utils.clip_grad_norm_(rt.trainable.parameters(), 1)
            opt.step()
        for p, original in frozen:
            self.assertIsNone(p.grad)
            torch.testing.assert_close(p, original, rtol=0, atol=0)

    def test_matched_training_evaluation_reuse_and_mismatch_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = fixtures.args_for(root)
            run.save(args.initialization, {'configuration': run.initialization_configuration(args),
                                           'state': self.source})
            reference = root / 'reference'; reference.mkdir()
            config = run.configuration(args)
            write(reference / 'configuration.json', config)
            write(reference / 'completed.json', {'configuration': config, 'stage': 'all',
                                                  'verifier_unchanged': True})
            offsets = {'first_proposal_offsets': [7], 'prompt_offsets': [0]}
            write(reference / 'evaluation_protocol.json', offsets)
            value = {'rejection_pct': 10., 'kl': .1, 'per_window_tv': [.1], 'per_window_kl': [.1]}
            write(reference / 'first_proposal.json', {n: value for n in ('baseline', 'closed_form', 'distilled')})
            out = root / 'output'
            argv = ['identity', '--device', 'cpu', '--reference', str(reference), '--output', str(out),
                    '--initialization', str(args.initialization)]
            with patch.object(sys, 'argv', argv), \
                 patch.object(run.AutoModelForCausalLM, 'from_pretrained', side_effect=lambda *a, **k: fixtures.tiny_model()), \
                 patch.object(run.data, 'windows', return_value=self.ids), \
                 patch.object(identity, 'test_inputs', return_value=(self.ids, self.ids[:, :250], offsets)):
                identity.main()
                identity.main()
                with patch.object(run, 'train', side_effect=AssertionError('must reject before training')):
                    bad = dict(config, learning_rate=.01)
                    write(reference / 'configuration.json', bad)
                    write(reference / 'completed.json', {'configuration': bad, 'stage': 'all',
                                                         'verifier_unchanged': True})
                    with self.assertRaisesRegex(ValueError, 'Output configuration differs'):
                        identity.main()
            self.assertTrue(json.loads((out / 'completed.json').read_text())['verifier_unchanged'])
            self.assertEqual(len(json.loads((out / 'training.json').read_text())['steps']), 2)
            comparisons = json.loads((out / 'paired_comparisons.json').read_text())
            self.assertIn('identity_kl_minus_distilled_rejection_pp', comparisons)
            self.assertEqual(set(json.loads((out / 'first_proposal.json').read_text())), {'identity_kl'})
            self.assertEqual(len((out / 'comparison.csv').read_text().splitlines()), 5)
            with patch.object(run, 'configuration', return_value={}):
                with self.assertRaisesRegex(ValueError, 'Reference configuration differs'):
                    identity.matched_configuration(reference, args.initialization)


if __name__ == '__main__':
    unittest.main(verbosity=2)
