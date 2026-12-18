from math import inf
from statistics import fmean

from .agents import Agent, TurnOutcomeCache, legal_actions


def material(side):
    return sum(1 + p.hp / p.maxhp for p in side.pokemon[:3] if p.hp > 0)


def evaluate(state, index):
    a, b = material(state.side_one), material(state.side_two)
    if index:
        a, b = b, a
    if not a or not b:
        return 0 if a == b else (1 if a else -1)
    return (a - b) / 6


def expected(state, index, action, reply, cache, value):
    pair = (reply, action) if index else (action, reply)
    outcomes = cache.outcomes(*pair)
    return sum(o.percentage * value(state.apply_instructions(o))
               for o in outcomes if o.percentage > 0) / sum(o.percentage for o in outcomes)


def tactical(state, index, action, replies, cache, risk):
    values = [expected(state, index, action, reply.move_choice, cache,
                       lambda child: evaluate(child, index)) for reply in replies]
    return (1 - risk) * fmean(values) + risk * min(values)


class NamedAgent(Agent):
    def __init__(self):
        super().__init__(type(self).name)


class RulesV2(NamedAgent):
    name = "rules2"
    requires_outcome_cache = True
    risk = 0.35

    def choose_action(self, state, side_index, options, opponent_options, rng, outcome_cache=None):
        cache = outcome_cache or TurnOutcomeCache(state)
        return max(options, key=lambda o: tactical(
            state, side_index, o.move_choice, opponent_options, cache, self.risk
        )).move_choice


class MeanAgent(RulesV2):
    name = "mean"
    risk = 0


def estimate(option):

    return (option.total_score + 10) / (option.visits + 20)


class MctsV2(NamedAgent):
    name = "mcts2"
    requires_mcts = True

    def choose_action(self, state, side_index, options, opponent_options, rng):
        return max(options, key=estimate).move_choice


class HybridV2(RulesV2):
    name = "hybrid2"
    requires_mcts = True
    weight = 0.3

    def choose_action(self, state, side_index, options, opponent_options, rng, outcome_cache=None):
        cache = outcome_cache or TurnOutcomeCache(state)

        def score(o):
            short = tactical(state, side_index, o.move_choice, opponent_options, cache, self.risk)
            return (1 - self.weight) * (2 * estimate(o) - 1) + self.weight * short

        return max(options, key=score).move_choice


class AlphaBeta(Agent):
    name = "ab"
    requires_outcome_cache = True
    depth = 1
    prune = True

    def __init__(self):
        self.cells = self.skipped = 0

    def choose_action(self, state, side_index, options, opponent_options, rng, outcome_cache=None):
        return self.search(state, side_index, options, opponent_options,
                           self.depth, outcome_cache or TurnOutcomeCache(state))[1]

    def search(self, state, index, actions, replies, depth, cache):
        def continuation(child):
            score = evaluate(child, index)
            if depth == 1 or not material(child.side_one) or not material(child.side_two):
                return score

            return self.search(child, index, legal_actions(child, index),
                               legal_actions(child, 1-index), depth-1, TurnOutcomeCache(child))[0]

        alpha, best = -inf, None
        for action in actions:
            beta = inf
            for i, reply in enumerate(replies):
                self.cells += 1
                beta = min(beta, expected(state, index, action.move_choice,
                                          reply.move_choice, cache, continuation))
                if self.prune and beta <= alpha:
                    self.skipped += len(replies) - i - 1
                    break
            if beta > alpha:
                alpha, best = beta, action.move_choice
        return alpha, best


class FullMatrix(AlphaBeta):
    name = "full"
    prune = False


class DeepAlphaBeta(AlphaBeta):
    name = "ab2"
    depth = 2
