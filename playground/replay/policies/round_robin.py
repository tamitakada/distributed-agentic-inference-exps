"""round_robin: new sessions round robin over the workers; never migrates."""
from policies import Router, register


@register
class RoundRobin(Router):
    name = "round_robin"

    def __init__(self, args):
        super().__init__(args)
        self.placed = 0

    def route_session(self, session, state):
        worker = self.placed % len(state.workers)
        self.placed += 1
        return worker
