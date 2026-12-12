"""Teacher-forced simulator of QuantSpec self-speculative decoding on a Qwen3 decoder.

Two streams run through the layers in one pass over a sequence of T tokens.

Verifier stream: at position t it reads the cache its own pass wrote.  Tokens that have left the
full-precision buffer, j < n_q(t) = G * max(0, floor(t / G) - 1), are read at ~8 bits (upper +
lower code); the G..2G-1 most recent tokens are read in full precision.

Drafter stream: same queries-from-its-own-hidden-state rule, but old tokens are read from the
upper 4-bit code alone.  The stored cache is the verifier's (as in QuantSpec, where the target
pass writes the cache); only the current position's own key/value come from the drafter.

So drafter output at t is the first draft token after a verification that accepted everything up
to t, and verifier output at t is what that draft token is checked against.
"""
import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

import copy

from .quant import group_quant, group_quant_mixed, quantize_weight


class TunedLinear(torch.nn.Module):
    """A frozen (quantized) linear map with a trainable gain and bias per output channel.

    The gain rescales each output row, so it folds into that row's quantization scale and the
    stored integer codes are unchanged.
    """

    def __init__(self, linear, gain=True, bias=True):
        super().__init__()
        self.weight = torch.nn.Parameter(linear.weight.detach().clone(), requires_grad=False)
        rows = self.weight.shape[0]
        self.gain = torch.nn.Parameter(torch.ones(rows, device=self.weight.device), requires_grad=gain)
        self.bias = torch.nn.Parameter(torch.zeros(rows, device=self.weight.device), requires_grad=bias)

    def forward(self, x):
        return F.linear(x, self.weight) * self.gain + self.bias


class Sim:
    def __init__(self, model, group=128, bits=(4, 4), sink_fp=False, k_axis="channel", v_axis="token",
                 clip_k=None, clip_v=None, widen=1.0, draft_wbits=None, soft_range=False, tune=()):
        self.model = model
        self.core = model.model
        self.layers = self.core.layers
        self.group = group
        self.bits = tuple(bits)
        self.sink_fp = sink_fp
        self.axis = {"K": -2 if k_axis == "channel" else -1, "V": -2 if v_axis == "channel" else -1}
        self.fixed_clip = {"K": clip_k, "V": clip_v}
        self.widen = widen
        self.soft_range = soft_range
        # Drafter weights: the same layers, or a copy with every linear map rounded to draft_wbits.
        self.draft_layers = None
        self.tuned = []
        self.log_temp = None
        if draft_wbits or tune:
            self.draft_layers = copy.deepcopy(self.layers)
        if draft_wbits:
            with torch.no_grad():
                for module in self.draft_layers.modules():
                    if isinstance(module, torch.nn.Linear):
                        module.weight.copy_(quantize_weight(module.weight, draft_wbits))
        # Drafter-only distillation knobs: none of them touches the verifier or the stored cache.
        if "norm" in tune:
            for name, parameter in self.draft_layers.named_parameters():
                if "norm" in name:
                    parameter.requires_grad_(True)
                    self.tuned.append(parameter)
        if "gain" in tune or "bias" in tune:
            for layer in self.draft_layers:
                for parent, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                                      (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
                    for name in names:
                        module = TunedLinear(getattr(parent, name), "gain" in tune, "bias" in tune)
                        setattr(parent, name, module)
                        self.tuned += [p for p in (module.gain, module.bias) if p.requires_grad]
        if "temp" in tune:  # one temperature on the drafter's output logits
            self.log_temp = torch.zeros((), device=model.device, requires_grad=True)
            self.tuned.append(self.log_temp)
        config = model.config
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.width = config.head_dim
        self.rep = self.heads // self.kv_heads

    def first_scored(self):
        return 2 * self.group

    def qkv(self, layer, hidden, cos, sin):
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        batch, length, _ = x.shape
        shape = (batch, length, -1, self.width)
        q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
        v = attn.v_proj(x).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v

    def finish(self, layer, hidden, mixed):
        batch, heads, length, width = mixed.shape
        hidden = hidden + layer.self_attn.o_proj(mixed.transpose(1, 2).reshape(batch, length, heads * width))
        return hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    def expand(self, x):
        return x if self.rep == 1 else x.repeat_interleave(self.rep, dim=1)

    def attend(self, q, k, v, dk, dv, old, causal, scale, own=None):
        """q [B,H,T,d]; k, v full-precision cache [B,Hk,T,d]; dk, dv = (quantized - fp) on [:L]."""
        k_all, v_all = self.expand(k), self.expand(v)
        logits = q @ k_all.transpose(-1, -2)
        length = k.shape[2]
        if dk is not None:
            span = dk.shape[2]
            delta = (q @ self.expand(dk).transpose(-1, -2)) * old
            logits = logits + F.pad(delta, (0, length - span))
        if own is not None:
            own_k, own_v = self.expand(own[0]), self.expand(own[1])
            logits = logits + torch.diag_embed((q * (own_k - k_all)).sum(-1))
        weights = torch.softmax(logits * scale + causal, dim=-1)
        out = weights @ v_all
        if dv is not None:
            out = out + (weights[..., :dv.shape[2]] * old) @ self.expand(dv)
        if own is not None:
            out = out + weights.diagonal(dim1=-2, dim2=-1).unsqueeze(-1) * (own_v - v_all)
        return out

    def forward(self, ids, tf=None, draft=True, quant=True, stats=False, local=None, leaves=None):
        """Return final hidden states of the verifier ('p') and drafter ('q') streams.

        local: {term: weight} of layer-local terms.  When given, each layer's weighted sum is
        back-propagated at once and the hidden state is detached, so nothing is differentiated
        through depth (layer-wise fitting).  Layer-local terms, all relative squared errors:
          mse_k4, mse_k8, mse_v4, mse_v8   cache reconstruction
          attn      attention output, 4-bit read vs 8-bit read, same (verifier) queries
          attn_fp   attention output, 8-bit read vs full-precision read
          attn4_fp  attention output, 4-bit read vs full-precision read
          wk4, wk8, wv4, wv8               cache error weighted by the reader Gram (tf "weight")
        """
        core = self.core
        batch, length = ids.shape
        device = ids.device
        hidden_p = core.embed_tokens(ids)
        hidden_q = hidden_p
        position = torch.arange(length, device=device)[None].expand(batch, -1)
        cos, sin = core.rotary_emb(hidden_p, position)
        causal = torch.full((length, length), float("-inf"), device=device).triu(1)
        group = self.group
        count = max(0, length // group - 1) if quant else 0
        span = count * group
        old = None
        if span:
            t = torch.arange(length, device=device)
            limit = group * (t // group - 1).clamp_min(0)
            old = (torch.arange(span, device=device)[None] < limit[:, None])
            if self.sink_fp:
                old[:, 0] = False
            old = old.to(hidden_p.dtype)
        log = []
        for index, layer in enumerate(self.layers):
            scale = layer.self_attn.scaling
            q, k, v = self.qkv(layer, hidden_p, cos, sin)
            if leaves is not None:  # cut the graph at the cache so gradients w.r.t. it can be read
                k, v = k.detach().requires_grad_(), v.detach().requires_grad_()
                leaves.append((k, v))
            dk8 = dv8 = dk4 = dv4 = None
            if span:
                kr = tf.encode(index, "K", k) if tf is not None else k
                vr = tf.encode(index, "V", v) if tf is not None else v
                clip_k = tf.clip(index, "K") if tf is not None else None
                clip_v = tf.clip(index, "V") if tf is not None else None
                clip_k = self.fixed_clip["K"] if clip_k is None else clip_k
                clip_v = self.fixed_clip["V"] if clip_v is None else clip_v
                plan_k = tf.plan(index, "K") if tf is not None else None
                plan_v = tf.plan(index, "V") if tf is not None else None
                if plan_k is not None:  # per-channel bit allocation
                    k4, k8 = group_quant_mixed(kr, group, count, plan_k[0], sum(self.bits), plan_k[1], self.sink_fp)
                else:
                    k4, k8 = group_quant(kr, group, count, self.axis["K"], self.bits, skip_first=self.sink_fp,
                                         clip=clip_k, widen=self.widen, soft=self.soft_range)
                if plan_v is not None:
                    v4, v8 = group_quant_mixed(vr, group, count, plan_v[0], sum(self.bits), plan_v[1], self.sink_fp)
                else:
                    v4, v8 = group_quant(vr, group, count, self.axis["V"], self.bits, skip_first=self.sink_fp,
                                         clip=clip_v, widen=self.widen, soft=self.soft_range)
                k_old, v_old = k[:, :, :span], v[:, :, :span]
                if tf is not None:
                    dk4, dk8 = tf.decode(index, "K", k4, k8, kr[:, :, :span])
                    dv4, dv8 = tf.decode(index, "V", v4, v8, vr[:, :, :span])
                else:
                    dk8, dv8, dk4, dv4 = k8 - k_old, v8 - v_old, k4 - k_old, v4 - v_old
                if stats or local:
                    log.append({
                        "k4": dk4.square().sum() / k_old.square().sum(),
                        "k8": dk8.square().sum() / k_old.square().sum(),
                        "v4": dv4.square().sum() / v_old.square().sum(),
                        "v8": dv8.square().sum() / v_old.square().sum(),
                    })
                if local and tf is not None and getattr(tf, "weighted", None):
                    wk, wv = tf.weight(index, "K"), tf.weight(index, "V")
                    scale_k, scale_v = (k_old @ wk).square().sum(), (v_old @ wv).square().sum()
                    log[-1].update({
                        "wk4": (dk4 @ wk).square().sum() / scale_k, "wk8": (dk8 @ wk).square().sum() / scale_k,
                        "wv4": (dv4 @ wv).square().sum() / scale_v, "wv8": (dv8 @ wv).square().sum() / scale_v,
                    })
            mixed_p = self.attend(q, k, v, dk8, dv8, old, causal, scale)
            if local and span:
                entry, first = log[-1], self.first_scored()
                if any(name in local for name in ("attn", "attn4_fp")):
                    mixed_d = self.attend(q, k, v, dk4, dv4, old, causal, scale)
                if any(name in local for name in ("attn_fp", "attn4_fp")):
                    mixed_f = self.attend(q, k, v, None, None, None, causal, scale)
                    scale_f = mixed_f[:, :, first:].square().sum()
                if "attn" in local:
                    entry["attn"] = ((mixed_d - mixed_p)[:, :, first:].square().sum()
                                     / mixed_p[:, :, first:].square().sum())
                if "attn_fp" in local:
                    entry["attn_fp"] = (mixed_p - mixed_f)[:, :, first:].square().sum() / scale_f
                if "attn4_fp" in local:
                    entry["attn4_fp"] = (mixed_d - mixed_f)[:, :, first:].square().sum() / scale_f
                total = sum(weight * entry[name if name in entry else name[4:]]
                            for name, weight in local.items())
                total.backward()
                log[-1] = {name: float(value) for name, value in entry.items()}
                mixed_p = mixed_p.detach()
                hidden_p = hidden_p.detach()
            two = draft and (span or self.draft_layers is not None)
            if two:
                mine = layer if self.draft_layers is None else self.draft_layers[index]
                q_d, k_d, v_d = self.qkv(mine, hidden_q, cos, sin)
                mixed_q = self.attend(q_d, k, v, dk4, dv4, old, causal, scale, own=(k_d, v_d))
                hidden_q = self.finish(mine, hidden_q, mixed_q)
            hidden_p = self.finish(layer, hidden_p, mixed_p)
            if not two:
                hidden_q = hidden_p
        return {"p": hidden_p, "q": hidden_q, "stats": log}

    def logits(self, hidden, positions, draft=False):
        out = self.model.lm_head(self.core.norm(hidden[:, positions]))
        if draft and self.log_temp is not None:
            out = out * torch.exp(-self.log_temp)
        return out
