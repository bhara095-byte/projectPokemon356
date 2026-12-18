from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

from poke_engine import (
    State,
    generate_instructions,
    iterative_deepening_expectiminimax,
    monte_carlo_tree_search,
)
from pokemon_search_agent.agents import (
    ActionOption,
    ExpectiminimaxAgent,
    HybridAgent,
    MctsAgent,
    RandomAgent,
    RuleBasedAgent,
    TurnOutcomeCache,
    engine_action,
    legal_actions,
)
from pokemon_search_agent.teams import build_side, PILOT
from pokemon_search_agent import v2


TEAM_ONE = ["metagross", "pikachu", "rayquaza"]
TEAM_TWO = ["charizard", "gyarados", "lucario"]
TEAM_TWO_ITEMS = {
    "charizard": "life-orb",
    "gyarados": "leftovers",
    "lucario": "life-orb",
}


def new_state(swap_teams: bool, matchup=None, leads=(0, 0)) -> State:
    if matchup is not None:
        teams = PILOT["teams"][matchup]
        teams = [t[i:] + t[:i] for t, i in zip(teams, leads)]
        items = dict(TEAM_TWO_ITEMS, garchomp="life-orb", gengar="black-sludge")
        a, b = [build_side(team, pilot=True, item_choices=items) for team in teams]
        return State(side_one=b if swap_teams else a, side_two=a if swap_teams else b)
    side_one = build_side(TEAM_TWO, item_choices=TEAM_TWO_ITEMS) if swap_teams else build_side(TEAM_ONE)
    side_two = build_side(TEAM_ONE) if swap_teams else build_side(TEAM_TWO, item_choices=TEAM_TWO_ITEMS)
    return State(side_one=side_one, side_two=side_two)


def reversed_state(state: State) -> State:
    return State(
        side_one=state.side_two,
        side_two=state.side_one,
        weather=state.weather,
        weather_turns_remaining=state.weather_turns_remaining,
        terrain=state.terrain,
        terrain_turns_remaining=state.terrain_turns_remaining,
        trick_room=state.trick_room,
        trick_room_turns_remaining=state.trick_room_turns_remaining,
    )


def alive(side) -> bool:
    return any(pokemon.hp > 0 for pokemon in side.pokemon[:3])


AGENTS = {
    **{cls.name: cls for cls in (v2.RulesV2, v2.MctsV2, v2.HybridV2, v2.MeanAgent,
                                  v2.AlphaBeta, v2.FullMatrix, v2.DeepAlphaBeta)},
    "random": RandomAgent,
    "mcts": MctsAgent,
    "rules": RuleBasedAgent,
    "hybrid": HybridAgent,
    "expecti": ExpectiminimaxAgent,
}


def play_game(seed, swap_teams, agent_one, agent_two, iterations, max_turns, duration_ms, matchup=None, leads=(0, 0)) -> dict:
    rng = random.Random(seed)
    state = new_state(swap_teams, matchup, leads)
    policy_rng = [random.Random(f"{seed}-{name}") for name in (agent_one, agent_two)]
    policy_one, policy_two = AGENTS[agent_one](), AGENTS[agent_two]()
    turns = switches = 0
    mcts_search_seconds = expectiminimax_search_seconds = decision_seconds = 0.0
    mcts_visits = mcts_calls = expectiminimax_calls = expectiminimax_max_depth = 0

    while alive(state.side_one) and alive(state.side_two) and turns < max_turns:
        policies = (policy_one, policy_two)
        uses_mcts = any(agent.requires_mcts for agent in policies)
        direct_one = (
            legal_actions(state, 0)
            if not policy_one.requires_mcts and not policy_one.requires_expectiminimax
            else None
        )
        direct_two = (
            legal_actions(state, 1)
            if not policy_two.requires_mcts and not policy_two.requires_expectiminimax
            else None
        )
        search = None
        expecti_one_result = expecti_two_result = None
        if uses_mcts:
            start = time.perf_counter()
            search = monte_carlo_tree_search(state, iterations=iterations)
            mcts_search_seconds += time.perf_counter() - start
            mcts_visits += search.total_visits
            mcts_calls += 1
        if policy_one.requires_expectiminimax:
            start = time.perf_counter()
            expecti_one_result = iterative_deepening_expectiminimax(
                state, duration_ms=duration_ms
            )
            expectiminimax_search_seconds += time.perf_counter() - start
            expectiminimax_calls += 1
            expectiminimax_max_depth = max(
                expectiminimax_max_depth, expecti_one_result.depth_searched
            )
        if policy_two.requires_expectiminimax:
            start = time.perf_counter()
            expecti_two_result = iterative_deepening_expectiminimax(
                reversed_state(state), duration_ms=duration_ms
            )
            expectiminimax_search_seconds += time.perf_counter() - start
            expectiminimax_calls += 1
            expectiminimax_max_depth = max(
                expectiminimax_max_depth, expecti_two_result.depth_searched
            )
        expecti_one = (
            [ActionOption(choice) for choice in expecti_one_result.side_one]
            if expecti_one_result else None
        )
        expecti_two = (
            [ActionOption(choice) for choice in expecti_two_result.side_one]
            if expecti_two_result else None
        )
        options_one = (
            search.side_one if policy_one.requires_mcts else
            expecti_one if policy_one.requires_expectiminimax else direct_one
        )
        options_two = (
            search.side_two if policy_two.requires_mcts else
            expecti_two if policy_two.requires_expectiminimax else direct_two
        )
        start = time.perf_counter()
        outcome_cache = (
            TurnOutcomeCache(state)
            if any(agent.requires_outcome_cache for agent in policies)
            else None
        )
        def optional_context(agent, expecti_result):
            context = {}
            if agent.requires_outcome_cache:
                context["outcome_cache"] = outcome_cache
            if agent.requires_expectiminimax:
                context["expecti_result"] = expecti_result
            return context
        choices = []
        for i, (policy, own, other, result) in enumerate((
            (policy_one, options_one, options_two, expecti_one_result),
            (policy_two, options_two, options_one, expecti_two_result),
        )):
            choice = policy.choose_action(state, i, own, other, policy_rng[i],
                                          **optional_context(policy, result))
            if choice not in {o.move_choice for o in own}:
                raise ValueError(f"Invalid choice {choice} by {policy.name} at {seed}/{turns}")
            choices.append(choice)
        decision_seconds += time.perf_counter() - start
        switches += sum(choice.startswith("switch ") for choice in choices)
        instructions = generate_instructions(
            state, engine_action(choices[0]), engine_action(choices[1])
        )
        outcome = rng.choices(
            instructions, weights=[item.percentage for item in instructions], k=1
        )[0]
        state = state.apply_instructions(outcome)
        turns += 1

    side_one_alive, side_two_alive = alive(state.side_one), alive(state.side_two)
    winner = "draw" if side_one_alive == side_two_alive else (
        "side_one" if side_one_alive else "side_two"
    )
    agent_winner = winner if winner == "draw" else (
        agent_one if winner == "side_one" else agent_two
    )
    return {
        "seed": seed,
        "lead_a": leads[0], "lead_b": leads[1],
        "matchup": matchup if matchup is not None else "legacy",
        "cells": sum(getattr(p, "cells", 0) for p in policies),
        "skipped": sum(getattr(p, "skipped", 0) for p in policies),
        "teams_swapped": swap_teams,
        "agent_side_one": agent_one,
        "agent_side_two": agent_two,
        "winner": winner,
        "winner_agent": agent_winner,
        "turns": turns,
        "switches": switches,
        "remaining_side_one": sum(p.hp > 0 for p in state.side_one.pokemon[:3]),
        "remaining_side_two": sum(p.hp > 0 for p in state.side_two.pokemon[:3]),
        "hp_side_one": sum(p.hp for p in state.side_one.pokemon[:3]),
        "hp_side_two": sum(p.hp for p in state.side_two.pokemon[:3]),
        "mcts_iterations_requested": iterations if mcts_calls else 0,
        "mcts_search_calls": mcts_calls,
        "mcts_visits_total": mcts_visits,
        "mcts_search_seconds": round(mcts_search_seconds, 6),
        "search_seconds": round(
            mcts_search_seconds + expectiminimax_search_seconds, 6
        ),
        "expectiminimax_duration_ms": duration_ms if expectiminimax_calls else 0,
        "expectiminimax_search_calls": expectiminimax_calls,
        "expectiminimax_max_depth": expectiminimax_max_depth,
        "expectiminimax_search_seconds": round(expectiminimax_search_seconds, 6),
        "agent_decision_seconds": round(decision_seconds, 6),
        "turn_limit_reached": turns == max_turns and side_one_alive and side_two_alive,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=5, help="repeats of the four-way side/team swap")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--duration-ms", type=int, default=20)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--csv", type=Path, default=Path("results/latest.csv"))
    parser.add_argument("--agent-one", choices=AGENTS, default="random")
    parser.add_argument("--agent-two", choices=AGENTS, default="mcts")
    parser.add_argument("--matchup", type=int, choices=range(len(PILOT["teams"])))
    args = parser.parse_args()
    if args.pairs < 1 or args.max_turns < 1 or args.iterations < 1 or args.duration_ms < 1:
        parser.error("pairs, max-turns, iterations, and duration-ms must be positive")

    results = []
    for pair in range(args.pairs):
        for swap_teams in (False, True):
            assignments = (
                (args.agent_one, args.agent_two),
                (args.agent_two, args.agent_one),
            )
            for agent_one, agent_two in assignments:
                results.append(
                    play_game(
                        args.seed + pair,
                        matchup=args.matchup,
                        swap_teams=swap_teams,
                        agent_one=agent_one,
                        agent_two=agent_two,
                        iterations=args.iterations,
                        max_turns=args.max_turns,
                        duration_ms=args.duration_ms,
                    )
                )

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    counts = {args.agent_one: 0, args.agent_two: 0, "draw": 0}
    for result in results:
        counts[result["winner_agent"]] += 1
        print(result)
    print(f"games={len(results)} winners={counts} csv={args.csv}")


if __name__ == "__main__":
    main()
