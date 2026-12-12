"""CPU checks for precision, hierarchical storage, rejection, and cache rollover."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / 'src')]

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from runtime import (PaperRuntime, SharedCache, PackedTensor, PROJECTIONS,
                     pack_nibbles, unpack_nibbles, acceptance_decision)
from projections import fit_projections
from specdec.quant import hier_quant


torch.set_num_threads(2)


def tiny_runtime():
    torch.manual_seed(31)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=32, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=1, num_key_value_heads=1,
        head_dim=128, max_position_embeddings=2048, attention_dropout=0.0,
    )).half().eval().requires_grad_(False)
    return PaperRuntime(model)


class QuantizationTests(unittest.TestCase):
    def test_nibbles_and_hierarchical_reconstruction(self):
        codes = torch.arange(33).remainder(16).to(torch.uint8)
        packed = pack_nibbles(codes)
        self.assertEqual(packed.numel(),17)
        torch.testing.assert_close(unpack_nibbles(packed,codes.shape),codes)
        torch.manual_seed(11)
        for axis in (-2,-1):
            values = torch.randn(1,2,128,128).half()
            encoded = PackedTensor.encode(values,axis)
            lo,hi = hier_quant(values.float(),axis)
            torch.testing.assert_close(encoded.decode(True),lo.half(),rtol=0,atol=0)
            torch.testing.assert_close(encoded.decode(False),hi.half(),rtol=0,atol=0)
            self.assertEqual(encoded.upper.numel()+encoded.lower.numel(),values.numel())
            self.assertEqual(encoded.upper.dtype,torch.uint8)

    def test_commit_only_verified_prefix_and_rollover(self):
        cache = SharedCache(1)
        first = torch.arange(255).float().reshape(1,1,255,1).expand(1,1,255,128).half()
        cache.commit([(first,first)])
        self.assertEqual(cache.recent_length,255)
        pending = torch.ones(1,1,8,128).half()*500
        cache.commit([(pending,pending)],count=1)
        self.assertEqual(cache.length,256)
        self.assertEqual(cache.recent_length,128)
        self.assertEqual(cache.flushes,1)
        self.assertEqual(cache.recent[0][0][0,0,-1,0].item(),500)
        self.assertEqual(cache.read(0,True)[0].shape[-2],256)
        self.assertEqual(cache.read(0,False)[0].dtype,torch.float16)
        self.assertEqual(len(cache.packed[0]),1)

    def test_acceptance_and_residual_have_exact_target_marginal(self):
        # Sum the accepted and rejected masses analytically, avoiding a Monte Carlo test.
        p = torch.tensor([0.1,0.2,0.7])
        q = torch.tensor([0.6,0.3,0.1])
        accepted = torch.minimum(p,q)
        reject_probability = 1-accepted.sum()
        count, residual = acceptance_decision(torch.stack((p,p)),[q],[0],torch.tensor([0.99]))
        self.assertEqual(count,0)
        torch.testing.assert_close(accepted+reject_probability*residual,p)
        count, bonus = acceptance_decision(torch.stack((p,p)),[q],[2],torch.tensor([0.99]))
        self.assertEqual(count,1)
        torch.testing.assert_close(bonus,p)


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = tiny_runtime()

    def setUp(self):
        self.runtime.rotations = {}
        self.runtime.use_rotations = True

    def test_precision_and_verifier_unchanged(self):
        runtime = self.runtime
        before = {n:p.clone() for n,p in runtime.model.named_parameters()}
        cache = runtime.prefill(torch.arange(300)[None].remainder(32))
        self.assertEqual(cache.length,300)
        self.assertEqual(cache.recent_length,172)
        self.assertFalse(runtime.sink_fp)
        for pair in cache.recent:
            self.assertTrue(all(t.dtype==torch.float16 for t in pair))
        for n,p in runtime.model.named_parameters():
            self.assertEqual(p.dtype,torch.float16)
            torch.testing.assert_close(p,before[n],rtol=0,atol=0)
        self.assertTrue(any(not torch.equal(a,b) for a,b in
                            zip(runtime.layers.parameters(),runtime.draft_layers.parameters())))

    def test_block_and_incremental_verification_agree(self):
        runtime = self.runtime
        cache = runtime.prefill(torch.arange(300)[None].remainder(32))
        ids = torch.tensor([[2,4,6,8]])
        block,_ = runtime.block(ids,cache)
        suffix = [None]*len(runtime.layers)
        incremental = []
        for token in ids.split(1,dim=1):
            hidden,states = runtime.block(token,cache,suffix=suffix)
            incremental.append(hidden)
            suffix = [new if old is None else tuple(torch.cat((a,b),dim=-2) for a,b in zip(old,new))
                      for old,new in zip(suffix,states)]
        tv = (runtime.probabilities(block)-runtime.probabilities(torch.cat(incremental,dim=1))).abs().sum(-1)/2
        self.assertLess(tv.max().item(),0.002)
        self.assertEqual(cache.length,300)

    def test_rejection_discards_unverified_suffix(self):
        runtime = self.runtime
        ids = torch.arange(250)[None].remainder(32)
        cache = runtime.prefill(ids)
        old_recent = tuple(t.clone() for t in cache.recent[0])
        def reject_first(p,q,proposed,uniform):
            return 0,p[0]
        with patch('runtime.acceptance_decision',side_effect=reject_first):
            output,accepted,proposed = runtime.step(cache,torch.tensor([[5]]),4,
                                                   torch.Generator().manual_seed(7))
        self.assertEqual(accepted,0)
        self.assertEqual(proposed,4)
        self.assertEqual(len(output),1)
        self.assertEqual(cache.length,251)
        self.assertEqual(cache.recent_length,251)
        torch.testing.assert_close(cache.recent[0][0][...,:250,:],old_recent[0])

    def test_generation_crosses_buffer_boundary_without_overflow(self):
        runtime = self.runtime
        ids = torch.arange(250)[None].remainder(32)
        result = runtime.generate(ids,24,8,seed=19,return_cache=True)
        self.assertEqual(len(result['tokens']),24)
        self.assertEqual(result['cache_length'],250+24-1)
        self.assertGreaterEqual(result['cache_flushes'],1)
        self.assertLess(result['recent_length'],256)
        self.assertGreaterEqual(result['recent_length'],128)
        ar = runtime.generate(ids,8,0,seed=19)
        self.assertEqual(ar['rounds'],8)
        self.assertEqual(ar['accepted'],0)

    def test_fp16_calibration_and_five_projection_install(self):
        runtime = self.runtime
        before = {n:p.clone() for n,p in runtime.model.named_parameters()}
        ids = torch.arange(4*384).reshape(4,384).remainder(32)
        state = fit_projections(runtime,ids,rank=4,names_to_fit=PROJECTIONS,
                                cap_norm=False,ridge_fraction=0.0)
        self.assertEqual(set(state['projections']),set(PROJECTIONS))
        packed = {'projections':{k:tuple(v.half() for v in pair)
                                  for k,pair in state['projections'].items()}}
        runtime.install(packed)
        output = runtime.forward(ids[:1])
        self.assertEqual(output['p'].dtype,torch.float16)
        self.assertTrue(torch.isfinite(output['q']).all().item())
        for n,p in runtime.model.named_parameters():
            torch.testing.assert_close(p,before[n],rtol=0,atol=0)
        runtime.use_rotations = False
        baseline = runtime.forward(ids[:1])
        torch.testing.assert_close(output['p'],baseline['p'],rtol=0,atol=0)
        self.assertGreater((output['q']-baseline['q']).abs().max().item(),0)


class PipelineTests(unittest.TestCase):
    def test_calibration_selection_and_report_with_96_coordinates(self):
        import run as experiment
        model = tiny_runtime().model
        def windows(split, count, length, seed=None):
            generator = torch.Generator().manual_seed(101 if seed is None else seed)
            return torch.randint(0,32,(count,length),generator=generator)
        with tempfile.TemporaryDirectory(prefix='specdec-paper-') as directory:
            args = ['run.py','--device','cpu','--output',directory,'--calibration-windows','2',
                    '--tuning-prompts','1','--tuning-repeats','1','--output-tokens','5','--depths','1','2']
            with patch.object(sys,'argv',args), \
                 patch.object(experiment.AutoModelForCausalLM,'from_pretrained',return_value=model), \
                 patch.object(experiment.data,'windows',side_effect=windows), \
                 patch.object(experiment,'test_inputs',return_value=(windows('test',1,384),
                              windows('test',1,255),{'first_proposal_offsets':[0],'prompt_offsets':[0]})):
                experiment.main()
            out = Path(directory)
            completed = json.loads((out/'completed.json').read_text())
            self.assertTrue(completed['verifier_unchanged'])
            self.assertEqual(completed['configuration']['verifier_weight_bits'],16)
            checkpoint = torch.load(out/'rotations_fp16.pt',weights_only=True)
            for b,o in checkpoint['state']['projections'].values():
                self.assertEqual(b.shape[-1],96)
                self.assertEqual(o.shape[-1],96)
                self.assertEqual(b.dtype,torch.float16)
            selection = json.loads((out/'selection.json').read_text())
            self.assertEqual(selection['split'],'validation')
            self.assertEqual(set(selection['methods']),{'baseline','rotation'})
            self.assertTrue((out/'comparison.csv').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
