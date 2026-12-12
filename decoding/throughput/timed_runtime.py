"""SpecDec poster timing wrapper. Use rounds mode to measure decode throughput."""
import bisect
import time

import torch
from paper.runtime import PaperRuntime, synchronize, acceptance_decision


class Recorder:
    """Preallocated CUDA events; records only, never synchronizes."""

    def __init__(self, size):
        self.pool = [torch.cuda.Event(enable_timing=True) for _ in range(size)]
        self.grown = 0
        self.reset("rounds")

    def reset(self, mode):
        if mode not in ("rounds", "phases", "nested"):
            raise ValueError(mode)
        self.chain_on = mode == "phases"
        self.nested_on = mode == "nested"
        self.used = 0
        self.rounds = []      # event index at each round start
        self.chain = []       # (label, start index, end index), contiguous within a round
        self.nested = []      # (label, start index, end index), inside chain intervals
        self.last = None

    def mark(self):
        if self.used == len(self.pool):
            self.pool.append(torch.cuda.Event(enable_timing=True))
            self.grown += 1
        event = self.pool[self.used]
        event.record()
        self.used += 1
        return self.used - 1

    def round_start(self):
        index = self.mark()
        if self.chain_on and self.last is not None:
            self.chain.append(("other", self.last, index))
        self.rounds.append(index)
        self.last = index

    def cut(self, label):
        if self.chain_on:
            index = self.mark()
            self.chain.append((label, self.last, index))
            self.last = index

    def finish(self):
        index = self.mark()
        if self.chain_on:
            self.chain.append(("other", self.last, index))
        self.rounds.append(index)

    def elapsed(self, start, end):
        return self.pool[start].elapsed_time(self.pool[end])


class TimedRuntime(PaperRuntime):
    def __init__(self, model, recorder):
        self.recorder = recorder
        super().__init__(model)

    def _hook(self, layer, name):
        def apply(module, args, output):
            if self.use_rotations and name in self.rotations:
                rec = self.recorder
                start = rec.mark() if rec.nested_on else None
                b, right = self.rotations[name]
                x = output.float()
                result = (x + (x @ b[layer]) @ right[layer]).to(output.dtype)
                if start is not None:
                    rec.nested.append(("rotation", start, rec.mark()))
                return result
            return output
        return apply

    def _time_reads(self, cache):
        rec, read = self.recorder, cache.read

        def timed_read(layer, draft):
            if not rec.nested_on:
                return read(layer, draft)
            start = rec.mark()
            result = read(layer, draft)
            rec.nested.append(("kv_read_draft" if draft else "kv_read_verify", start, rec.mark()))
            return result
        cache.read = timed_read

    @torch.no_grad()
    def step(self, cache, pending, depth, generator):
        rec = self.recorder
        depth = min(depth, cache.capacity - cache.recent_length - 1)
        draft_suffix = [None] * len(self.layers)
        proposed, distributions = [], []
        token = pending
        for _ in range(depth):
            h, states = self.block(token, cache, draft=True, suffix=draft_suffix)
            q = self.probabilities(h)[0, -1]
            token = torch.multinomial(q, 1, generator=generator).reshape(1, 1)
            proposed.append(int(token.item()))
            distributions.append(q)
            rec.cut("draft")
            draft_suffix = [new if old is None else tuple(torch.cat((a, b), dim=-2)
                            for a, b in zip(old, new)) for old, new in zip(draft_suffix, states)]
            rec.cut("kv_draft_append")
        verify_ids = torch.cat((pending, torch.tensor([proposed], device=self.device, dtype=torch.long)), dim=1)
        rec.cut("other")
        h, verified = self.block(verify_ids, cache)
        p = self.probabilities(h)[0]
        rec.cut("verify")
        uniform = torch.rand(depth, device=self.device, generator=generator)
        accepted, correction = acceptance_decision(p, distributions, proposed, uniform)
        extra = int(torch.multinomial(correction, 1, generator=generator).item())
        rec.cut("reject")
        cache.commit(verified, accepted + 1)
        rec.cut("kv_commit")
        return proposed[:accepted] + [extra], accepted, depth

    @torch.no_grad()
    def generate(self, ids, max_new_tokens, depth, seed=0, mode="rounds"):
        if ids.shape[0] != 1 or ids.shape[1] < 1 or max_new_tokens < 1 or depth < 0:
            raise ValueError("Generation requires one nonempty prompt, positive length, and depth >= 0")
        rec = self.recorder
        rec.reset("rounds")
        synchronize(self.device)
        prefill_started = time.perf_counter()
        cache = self.prefill(ids[:, :-1])
        synchronize(self.device)
        prefill_seconds = time.perf_counter() - prefill_started
        self._time_reads(cache)
        rec.reset(mode)
        pending = ids[:, -1:]
        generator = torch.Generator(device=self.device).manual_seed(seed)
        generated, accepted, proposed, rounds = [], 0, 0, 0
        per_round = []
        synchronize(self.device)
        started = time.perf_counter()
        while len(generated) < max_new_tokens:
            rec.round_start()
            remaining = max_new_tokens - len(generated)
            new, n_accept, n_propose = self.step(cache, pending, min(depth, remaining - 1), generator)
            generated.extend(new)
            pending = torch.tensor([[new[-1]]], device=self.device)
            accepted += n_accept
            proposed += n_propose
            rounds += 1
            per_round.append((n_accept, n_propose))
        rec.finish()
        synchronize(self.device)
        seconds = time.perf_counter() - started
        return {"tokens": generated, "accepted": accepted, "proposed": proposed,
                "rounds": rounds, "decode_seconds": seconds,
                "tokens_per_second": len(generated) / seconds, "prefill_seconds": prefill_seconds,
                "cache_flushes": cache.flushes, "cache_length": cache.length,
                "recent_length": cache.recent_length, "nominal_depth": depth,
                "per_round": per_round, "events": self._read_events(rounds)}

    def _read_events(self, rounds):
        """After the end-of-decode synchronize: per-round times in ms."""
        rec = self.recorder
        bounds = rec.rounds
        if len(bounds) != rounds + 1:
            raise AssertionError("One event per round start plus one final event expected")
        out = {"round_ms": [rec.elapsed(a, b) for a, b in zip(bounds, bounds[1:])],
               "decode_event_ms": rec.elapsed(bounds[0], bounds[-1]), "events_recorded": rec.used}
        if rec.chain_on:
            labels, intervals, key = ("draft", "kv_draft_append", "other", "verify", "reject",
                                      "kv_commit"), rec.chain, "phases_ms"
        elif rec.nested_on:
            labels, intervals, key = ("rotation", "kv_read_draft", "kv_read_verify"), rec.nested, "nested_ms"
        else:
            return out
        table = [dict.fromkeys(labels, 0.0) for _ in range(rounds)]
        starts = bounds[:-1]
        # An interval belongs to the round whose start event is the last one at or before
        # its own start event; the "other" interval that closes round r ends at the start
        # event of round r+1, so the chain partitions each round exactly.
        for label, a, b in intervals:
            table[bisect.bisect_right(starts, a) - 1][label] += rec.elapsed(a, b)
        out[key] = table
        return out
