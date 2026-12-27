"""Hold requests until the planner finds them a route."""
import asyncio
from collections import deque

LATE_SHARE = 20      # every n-th dispatch goes to a request that already missed its target
SCAN = 12            # waiting requests considered per pass


class QueueFull(Exception):
    pass


class Scheduler:
    def __init__(self, cfg, planner, nodes, clock):
        self.cfg, self.planner, self.nodes, self.clock = cfg, planner, nodes, clock
        self.queue, self.late = [], deque()      # items: (request, exclude, future)
        self.sent = 0

    def usable(self, exclude=()):
        now = self.clock()
        return [n for n in self.nodes if n.usable(now) and n.url not in exclude]

    def depth(self):
        return len(self.queue) + len(self.late)

    async def route(self, req, exclude=()):
        """Wait for a route. Raises QueueFull, TimeoutError or LookupError (no usable node)."""
        if not self.usable(exclude):
            raise LookupError("no healthy node")
        if self.depth() >= self.cfg.queue_limit:
            raise QueueFull
        item = (req, exclude, asyncio.get_running_loop().create_future())
        self.queue.append(item)
        # tightest deadline first: arrival minus the prefill time still needed
        self.queue.sort(key=lambda i: i[0].arrived - i[0].tokens * 1.2e-4)
        self.pump()
        try:
            left = req.arrived + self.cfg.queue_timeout - self.clock()
            return await asyncio.wait_for(item[2], max(0.001, left))
        except BaseException:
            # cancelled or timed out just as a node was reserved: give the reservation back
            future = item[2]
            if future.done() and not future.cancelled() and not future.exception():
                future.result()[1].close()
            raise
        finally:
            for q in (self.queue, self.late):
                if item in q:
                    q.remove(item)

    def _try(self, item, late):
        """Resolve one waiting request. The caller removes it from its queue if True."""
        req, exclude, future = item
        if future.done():
            return True
        nodes = self.usable(exclude)
        if not nodes:
            future.set_exception(LookupError("no healthy node"))
            return True
        choice = self.planner.plan(req, nodes, self.clock(), late=late)
        if not choice:
            return False
        now = self.clock()
        # reserve before anyone else plans, so a burst cannot pile onto one node
        ticket = choice.node.begin(req.id, req.tokens, choice.new_tokens, req.max_tokens, now,
                                   "prefill" if choice.action == "split" else "stream")
        choice.node.prefix.add(req.chain)
        future.set_result((choice, ticket))
        self.sent += 1
        return True

    def pump(self):
        now, cfg = self.clock(), self.cfg
        for n in self.nodes:
            n.expire(now)
        progress = True
        while progress:
            progress = False
            if self.late and self.sent % LATE_SHARE == LATE_SHARE - 1 and self._try(self.late[0], True):
                self.late.popleft()
                progress = True
                continue
            for i, item in enumerate(self.queue[:SCAN]):
                if now - item[0].arrived > cfg.ttft * 0.88:
                    self.late.append(self.queue.pop(i))
                    progress = True
                    break
                if self._try(item, False):
                    del self.queue[i]
                    progress = True
                    break
            if not progress and self.late and not self.queue and self._try(self.late[0], True):
                self.late.popleft()
                progress = True
