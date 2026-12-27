"""One simulated vLLM instance: continuous batching, chunked prefill, KV limits, preemption.

A step runs every decoding sequence for one token and spends the rest of the token budget
on prefill chunks, like vLLM's scheduler. Steps cost O(1) in the number of decoding
sequences because a sequence is stored by the step number at which it will finish.
"""
import heapq
from collections import OrderedDict, deque
from itertools import count

BLOCK = 16
_ids = count()


class Job:
    """One piece of work on one node. kind: whole | prefill | decode."""
    __slots__ = ("id", "req", "kind", "tokens", "left", "gen", "joined", "finish_step",
                 "state", "src", "cached", "warm", "pend")

    def __init__(self, req, kind, src=None, warm=False):
        self.id = next(_ids)
        self.req, self.kind, self.src, self.warm = req, kind, src, warm
        self.tokens = req.prompt   # KV tokens needed before decoding (re)starts
        self.left = 0              # prompt tokens still to compute
        self.gen = 0               # output tokens produced
        self.joined = self.finish_step = 0
        self.cached = 0
        self.pend = 0              # router-side estimate of prefill work
        self.state = "wait"


class Node:
    def __init__(self, sim, spec, speed):
        self.sim, self.speed = sim, speed
        self.spec = spec
        self.id, self.role = spec["id"], spec["role"]
        self.max_seqs, self.max_batch = spec["max_seqs"], spec["max_batch"]
        self.cap = speed.kv_capacity
        self.alive, self.draining = True, False
        self.epoch = 0
        self.busy_time = 0.0
        self.steps = self.prompt_done = self.gen_done = self.preemptions = 0
        self._clear()

    def _clear(self):
        self.waiting, self.prefilling = deque(), []
        self.decoding, self.heap = OrderedDict(), []
        self.transferring = set()
        self.holds = {}            # request id -> tokens kept on P until D has pulled them
        self.kv = self.context = self.held = 0
        self.cache, self.cache_tokens = OrderedDict(), 0
        self.stepping, self.last_step, self.chunk_tokens = False, 0.0, 0

    # ---- read-outs
    @property
    def running(self):
        return len(self.decoding) + len(self.prefilling) + len(self.transferring)

    @property
    def load(self):
        return len(self.waiting) + self.running

    @property
    def usable(self):
        return self.alive and not self.draining

    def jobs(self):
        return [*self.waiting, *self.prefilling, *self.decoding, *self.transferring]

    def hit(self, req):
        """Prefix tokens of req that sit in this node's cache (whole blocks, never all)."""
        n = min(self.cache.get(req.group, 0), req.prefix, req.prompt - 1)
        return n // BLOCK * BLOCK

    # ---- work in and out
    def submit(self, job):
        self.waiting.append(job)
        self.kick()

    def kick(self):
        if self.alive and not self.stepping:
            self._start()

    def release_hold(self, req):
        size = self.holds.pop(req.id, 0)
        self.kv -= size
        self.held -= size
        self.kick()

    def transfer_done(self, job):
        self.transferring.discard(job)
        job.left, job.state = 1, "prefill"
        self._remember(job.req)
        self.prefilling.append(job)
        self.kick()

    def abort_transfer(self, job):
        self.transferring.discard(job)
        self.kv -= job.tokens
        self.kick()

    def kill(self):
        lost, holds = self.jobs(), list(self.holds)
        self.alive = False
        self.epoch += 1
        self._clear()
        return lost, holds

    # ---- prefix cache: lives in whatever KV space running requests do not need
    def _remember(self, req):
        if req.prefix < BLOCK:
            return
        self.cache_tokens += req.prefix - self.cache.pop(req.group, 0)
        self.cache[req.group] = req.prefix
        self._trim()

    def _schedule_cached(self, job, take):
        """vLLM registers prompt blocks in its prefix cache when it schedules them, so later
        requests can share them at once instead of waiting for the whole prompt to finish."""
        if job.tokens - job.left + take >= job.req.prefix and job.req.group not in self.cache:
            self._remember(job.req)

    def _trim(self):
        while self.cache and self.cache_tokens > self.cap - self.kv:
            self.cache_tokens -= self.cache.popitem(last=False)[1]

    # ---- the scheduler
    def _start(self):
        assert not self.stepping, "a node can only run one step at a time"
        preempted = False
        while self.decoding and self.kv + len(self.decoding) > self.cap:
            self._preempt()
            preempted = True
        n = len(self.decoding)
        budget = self.max_batch - n
        chunks = []
        for job in self.prefilling:
            if budget <= 0:
                break
            take = min(job.left, budget)
            budget -= take
            chunks.append((job, take))
            self._schedule_cached(job, take)
        while self.waiting and not preempted and budget > 0 and self.running < self.max_seqs:
            job = self.waiting[0]
            if self.kv + job.tokens > self.cap:
                break
            self.waiting.popleft()
            self.kv += job.tokens
            job.cached = self.hit(job.req)
            if job.req.group in self.cache:
                self.cache.move_to_end(job.req.group)
            if job.kind == "decode" and job.gen == 0:
                job.state = "transfer"
                self.transferring.add(job)
                self.sim.start_transfer(self, job)
                continue
            if job.warm:           # P already computed this prompt; its blocks are cached
                job.cached = max(job.cached, (job.tokens - 1) // BLOCK * BLOCK)
                job.warm = False
            job.left = job.tokens - job.cached
            job.state = "prefill"
            self.prefilling.append(job)
            take = min(job.left, budget)
            budget -= take
            chunks.append((job, take))
            self._schedule_cached(job, take)
        self._trim()
        if not n and not chunks:
            self.last_step = 0.0
            return
        self.chunk_tokens = sum(c for _, c in chunks)
        dt = self.speed.step(self.chunk_tokens, n, self.context)
        self.stepping, self.last_step = True, dt
        self.sim.at(self.sim.now + dt, self._end, self.epoch, n, chunks, dt)

    def _end(self, epoch, n, chunks, dt):
        if epoch != self.epoch:
            return
        # `stepping` stays True while callbacks run: they may submit new work here, and a
        # node must never run two steps at once
        self.busy_time += dt
        self.steps += 1
        self.kv += n
        self.context += n
        self.gen_done += n
        while self.heap and self.heap[0][0] <= self.steps:
            step, _, job = heapq.heappop(self.heap)
            if job.state == "decode" and job.finish_step == step:
                self._leave(job)
                job.gen = job.req.output
                self._finish(job)
        for job, take in chunks:
            job.left -= take
            self.prompt_done += take
            if job.left == 0:
                self.prefilling.remove(job)
                self._prefilled(job)
        self.stepping = False
        self._start()

    def _prefilled(self, job):
        self._remember(job.req)
        if job.kind == "prefill":
            job.state = "done"
            self.holds[job.req.id] = job.tokens
            self.held += job.tokens
            self.sim.prefill_done(self, job)
            return
        job.gen += 1               # the last prompt token yields one output token
        self.gen_done += 1
        self.sim.first_token(self, job)
        if job.gen >= job.req.output:
            self.kv -= job.tokens
            self._finish(job)
            return
        job.state, job.joined = "decode", self.steps
        job.finish_step = self.steps + job.req.output - job.gen
        self.decoding[job] = None
        self.context += job.tokens
        heapq.heappush(self.heap, (job.finish_step, job.id, job))

    def _leave(self, job):
        del self.decoding[job]
        held = job.tokens + self.steps - job.joined
        self.kv -= held
        self.context -= held

    def _preempt(self):
        """Out of KV: drop the youngest sequence and recompute it later, as vLLM does."""
        job = next(reversed(self.decoding))
        self._leave(job)
        job.gen += self.steps - job.joined
        job.tokens = job.req.prompt + job.gen
        job.state, job.finish_step = "wait", -1
        self.preemptions += 1
        self.waiting.appendleft(job)

    def _finish(self, job):
        job.state = "done"
        self.sim.finished(self, job)
