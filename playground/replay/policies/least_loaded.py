"""least_loaded: the worker with the fewest active sessions (in a turn: in an LLM call, waiting for one, or
on a tool; not between turns), for new sessions and, with --migrate, at every routing point. The session
itself is not counted. Ties: stay put; a new session: the lowest index."""
from policies import Router, register


@register
class LeastLoaded(Router):
    name = "least_loaded"

    @staticmethod
    def least(session, state):
        def load(w):
            return sum(s.active and s is not session for s in w.sessions.values())
        return min(state.workers, key=lambda w: (load(w), w.index != session.worker, w.index)).index

    def route_session(self, session, state):
        return self.least(session, state)

    def route_turn(self, session, turn, state):
        return self.least(session, state)

    def route_call(self, session, call, state):
        return self.least(session, state)
