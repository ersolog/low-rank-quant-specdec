"""Check KL gradients, fixed-target invariants, checkpointing, and saved evaluation."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT/"src")]

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from distill.runtime import DistillRuntime, TrainableCorrections, train_window, kl_loss
from distill import run, evaluate
from projections import fit_projections

torch.set_num_threads(2)


def tiny_model():
    torch.manual_seed(31)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=32,hidden_size=128,intermediate_size=256,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=64,
        max_position_embeddings=2048,attention_dropout=0.0)).half().eval().requires_grad_(False)


def args_for(out):
    return SimpleNamespace(model=run.MODEL, calibration_windows=1, steps=2, learning_rate=1.5e-4,
                           loss_scale=128, initialization=Path(out)/"source.pt")


class DistillationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = torch.arange(1024)[None].remainder(32)
        rt = DistillRuntime(tiny_model())
        state = fit_projections(rt, cls.ids[:,:384], 4, cap_norm=False, ridge_fraction=0,
                                names_to_fit=run.initialization_configuration(args_for('.'))['projections'])
        cls.initial = {"projections": {n:tuple(t.half() for t in pair)
                                      for n,pair in state["projections"].items()}}

    def setUp(self):
        self.rt = DistillRuntime(tiny_model())
        self.rt.trainable = TrainableCorrections(self.initial, "cpu")

    def test_differentiable_path_matches_reference_and_preserves_teacher_cache(self):
        rt = self.rt
        cache = rt.prefill(self.ids[:,:300])
        chunk = self.ids[:,300:428]
        target, states = rt.block(chunk,cache)
        before = [(p.upper.clone(),p.lower.clone()) for layer in cache.packed for pair in layer for p in pair]
        with torch.no_grad():
            expected,_ = rt.block(chunk,cache,draft=True,teacher_current=states)
            actual = rt.training_block(chunk,cache,states)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        rt.trainable = None
        rt.install(self.initial)
        frozen,_ = rt.block(chunk,cache,draft=True,teacher_current=states)
        tv = (rt.probabilities(actual)-rt.probabilities(frozen)).abs().sum(-1)/2
        self.assertLess(tv.max().item(),0.001)
        teacher_again,_ = rt.block(chunk,cache)
        torch.testing.assert_close(target,teacher_again,rtol=0,atol=0)
        after = [(p.upper,p.lower) for layer in cache.packed for pair in layer for p in pair]
        for x,y in zip(before,after):
            for a,b in zip(x,y): torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertEqual(cache.length,300)

    def test_full_vocabulary_kl_matches_definition_and_detaches_teacher(self):
        rt = self.rt
        hidden = torch.randn(1,3,128).half().requires_grad_()
        target = torch.randn_like(hidden).requires_grad_()
        value = kl_loss(rt,hidden,target)
        with torch.no_grad():
            p,q = rt.probabilities(target),rt.probabilities(hidden)
            expected = (p*(p.log()-q.log())).sum(-1).mean()
        torch.testing.assert_close(value,expected,atol=1e-6,rtol=1e-5)
        value.backward()
        self.assertIsNone(target.grad)
        self.assertGreater(hidden.grad.float().norm().item(),0)

    def test_1024_token_kl_updates_bases_and_rotations_only(self):
        rt = self.rt
        frozen = [(p,p.clone()) for p in list(rt.model.parameters())+list(rt.draft_layers.parameters())]
        before = {n:p.clone() for n,p in rt.trainable.named_parameters()}
        opt = torch.optim.Adam(rt.trainable.parameters(),lr=1.5e-4,betas=(0.9,0.99))
        loss = train_window(rt,self.ids)
        self.assertGreater(loss,0)
        for name,p in rt.trainable.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
            self.assertGreater(p.grad.norm().item(),0,name)
            p.grad.div_(128)
        torch.nn.utils.clip_grad_norm_(rt.trainable.parameters(),1)
        opt.step()
        for name,p in rt.trainable.named_parameters():
            self.assertFalse(torch.equal(before[name],p),name)
        for p,old in frozen:
            self.assertIsNone(p.grad)
            torch.testing.assert_close(p,old,rtol=0,atol=0)
        for layers in rt.trainable.projections.values():
            for correction in layers:
                b,o = correction.factors()
                for m in (b,o):
                    torch.testing.assert_close(m.T@m,torch.eye(m.shape[-1]),atol=2e-5,rtol=2e-5)

    def test_checkpoint_gradients_match_uncheckpointed_forward(self):
        rt = self.rt
        loss = train_window(rt,self.ids[:,:384],checkpoint_layers=True)
        gradients = [p.grad.clone() for p in rt.trainable.parameters()]
        rt.trainable.zero_grad(set_to_none=True)
        plain_loss = train_window(rt,self.ids[:,:384],checkpoint_layers=False)
        self.assertEqual(loss,plain_loss)
        for old,p in zip(gradients,rt.trainable.parameters()):
            torch.testing.assert_close(p.grad,old,rtol=1e-5,atol=1e-7)

    def test_96_coordinate_initialization_has_finite_training_gradients(self):
        state = fit_projections(self.rt,self.ids,48,cap_norm=False,ridge_fraction=0,
                                names_to_fit=tuple(self.initial['projections']))
        for b,o in state['projections'].values():
            self.assertEqual(b.shape[-1],96)
            self.assertEqual(o.shape[-1],96)
        self.rt.trainable = TrainableCorrections(state,'cpu')
        loss = train_window(self.rt,self.ids)
        self.assertGreater(loss,0)
        for p in self.rt.trainable.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_export_reload_and_generation_remain_valid(self):
        rt = self.rt
        with torch.no_grad():
            for layers in rt.trainable.projections.values():
                for correction in layers: correction.delta.normal_(std=0.01)
        cache = rt.prefill(self.ids[:,:250])
        chunk = self.ids[:,250:254]
        dynamic,_ = rt.block(chunk,cache,draft=True)
        packed = rt.trainable.export()
        rt.trainable = None
        rt.install(packed)
        reloaded,_ = rt.block(chunk,cache,draft=True)
        tv = (rt.probabilities(dynamic)-rt.probabilities(reloaded)).abs().sum(-1)/2
        self.assertLess(tv.max().item(),0.001)
        generated = rt.generate(self.ids[:,:250],20,4,seed=9)
        self.assertEqual(len(generated['tokens']),20)
        self.assertGreaterEqual(generated['cache_flushes'],1)

    def test_resume_continues_same_optimizer_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            args=args_for(out)
            config={'fit_seed':807,'objective':'KL'}
            windows=self.ids[:,:384]
            full=out/'full'; full.mkdir()
            resumed=out/'resume'; resumed.mkdir()
            with patch.object(run.data,'windows',return_value=windows):
                uninterrupted=run.train(self.rt,args,full,config,self.initial)
            rt=DistillRuntime(tiny_model())
            rt.trainable=TrainableCorrections(self.initial,'cpu')
            opt=torch.optim.Adam(rt.trainable.parameters(),lr=run.learning_rate(0,2,args.learning_rate),betas=(0.9,0.99))
            loss=train_window(rt,windows)
            for p in rt.trainable.parameters(): p.grad.div_(128)
            torch.nn.utils.clip_grad_norm_(rt.trainable.parameters(),1)
            opt.step()
            run.save(resumed/'training_state.pt',{'configuration':config,'parameters':rt.trainable.state_dict(),
                     'optimizer':opt.state_dict(),'records':[{'step':1,'kl':loss}],'step':1})
            with patch.object(run.data,'windows',return_value=windows):
                continued=run.train(rt,args,resumed,config,self.initial)
            for name,pair in uninterrupted['projections'].items():
                for a,b in zip(pair,continued['projections'][name]):
                    torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_train_evaluation_reports_and_configuration_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            args=args_for(out)
            run.save(args.initialization,{'configuration':run.initialization_configuration(args),'state':self.initial})
            output=out/'results'
            argv=['distill-run','--device','cpu','--steps','1','--calibration-windows','1',
                  '--tuning-prompts','1','--tuning-repeats','1','--output-tokens','9','--depths','1',
                  '--initialization',str(args.initialization),'--output',str(output)]
            ids=self.ids[:,:384]; prompts=self.ids[:,:250]
            with patch.object(sys,'argv',argv), \
                 patch.object(run.AutoModelForCausalLM,'from_pretrained',side_effect=lambda *a,**k:tiny_model()), \
                 patch.object(run.data,'windows',side_effect=lambda split,*a,**k:ids if split=='train' else prompts), \
                 patch.object(evaluate,'test_inputs',return_value=(ids,prompts,{})):
                run.main()
                run.main()  # Reuse the completed checkpoint, rather than retraining.
                with patch.object(sys,'argv',[*argv,'--learning-rate','0.001']):
                    with self.assertRaisesRegex(ValueError,'configuration differs'): run.main()
            self.assertTrue(json.loads((output/'completed.json').read_text())['verifier_unchanged'])
            self.assertTrue(json.loads((output/'configuration.json').read_text())['distillation'])
            self.assertEqual(set(json.loads((output/'first_proposal.json').read_text())),
                             {'baseline','closed_form','distilled'})
            self.assertIn('distilled_minus_closed_form_rejection_pp',
                          json.loads((output/'paired_comparisons.json').read_text()))
            self.assertTrue((output/'comparison.csv').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
