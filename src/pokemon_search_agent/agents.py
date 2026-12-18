"""Core battle agents. See v2.py for the revised agents and alpha-beta player."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import ClassVar

from poke_engine import (
    PokemonIndex,
    Side,
    State,
    calculate_damage,
    generate_instructions,
)


PRIORITY = {
    "quickattack": 1,
    "extremespeed": 2,
    "aquajet": 1,
    "bulletpunch": 1,
    "iceshard": 1,
}

MEGA_STONES = {
    "metagrossite", "charizarditex", "gyaradosite", "lucarionite",
    "scizorite", "garchompite", "gengarite",
}

MOVE_TYPES = {
    "meteormash": "steel", "zenheadbutt": "psychic", "earthquake": "ground",
    "icepunch": "ice", "thunderbolt": "electric", "voltswitch": "electric",
    "grassknot": "grass", "knockoff": "dark", "dragonclaw": "dragon",
    "extremespeed": "normal", "stoneedge": "rock", "flareblitz": "fire",
    "brickbreak": "fighting", "waterfall": "water", "crunch": "dark",
    "icefang": "ice", "closecombat": "fighting", "bulletpunch": "steel",
    "uturn": "bug", "superpower": "fighting", "firefang": "fire",
    "shadowball": "ghost", "sludgewave": "poison", "focusblast": "fighting",
    "hydropump": "water", "darkpulse": "dark", "icebeam": "ice",
    "firepunch": "fire", "playrough": "fairy", "aquajet": "water",
    "powerwhip": "grass", "gyroball": "steel", "thunderwave": "electric",
    "ironhead": "steel", "rockslide": "rock", "xscissor": "bug",
    "iciclecrash": "ice", "iceshard": "ice", "lowkick": "fighting",
    "bodyslam": "normal", "megahorn": "bug",
}

WEAKNESSES = {
    "normal": {"fighting"}, "fire": {"water", "ground", "rock"},
    "water": {"electric", "grass"}, "electric": {"ground"},
    "grass": {"fire", "ice", "poison", "flying", "bug"},
    "ice": {"fire", "fighting", "rock", "steel"},
    "fighting": {"flying", "psychic", "fairy"},
    "poison": {"ground", "psychic"}, "ground": {"water", "grass", "ice"},
    "flying": {"electric", "ice", "rock"}, "psychic": {"bug", "ghost", "dark"},
    "bug": {"fire", "flying", "rock"}, "rock": {"water", "grass", "fighting", "ground", "steel"},
    "ghost": {"ghost", "dark"}, "dragon": {"ice", "dragon", "fairy"},
    "dark": {"fighting", "bug", "fairy"}, "steel": {"fire", "fighting", "ground"},
    "fairy": {"poison", "steel"},
}
RESISTS = {
    "normal": set(), "fire": {"fire", "grass", "ice", "bug", "steel", "fairy"},
    "water": {"fire", "water", "ice", "steel"},
    "electric": {"electric", "flying", "steel"},
    "grass": {"water", "electric", "grass", "ground"},
    "ice": {"ice"}, "fighting": {"bug", "rock", "dark"},
    "poison": {"grass", "fighting", "poison", "bug", "fairy"},
    "ground": {"poison", "rock"}, "flying": {"grass", "fighting", "bug"},
    "psychic": {"fighting", "psychic"}, "bug": {"grass", "fighting", "ground"},
    "rock": {"normal", "fire", "poison", "flying"},
    "ghost": {"poison", "bug"}, "dragon": {"fire", "water", "electric", "grass"},
    "dark": {"ghost", "dark"},
    "steel": {"normal", "grass", "ice", "flying", "psychic", "bug", "rock", "dragon", "steel", "fairy"},
    "fairy": {"fighting", "bug", "dark"},
}
IMMUNITIES = {
    "normal": {"ghost"}, "electric": {"ground"}, "fighting": {"ghost"},
    "poison": {"steel"}, "ground": {"flying"}, "psychic": {"dark"},
    "ghost": {"normal"}, "dragon": {"fairy"},
}


@dataclass(frozen=True)
class ActionOption:
    move_choice: str
    visits: int = 0
    total_score: float = 0.0


class TurnOutcomeCache:

    def __init__(self, state: State):
        self.state = state
        self._outcomes = {}

    def outcomes(self, side_one_action: str, side_two_action: str):
        key = (side_one_action, side_two_action)
        if key not in self._outcomes:
            self._outcomes[key] = generate_instructions(
                self.state,
                engine_action(side_one_action),
                engine_action(side_two_action),
            )
        return self._outcomes[key]


def type_multiplier(move_type: str, defending_types) -> float:
    multiplier = 1.0
    for defending_type in defending_types:
        if defending_type == "typeless":
            continue
        if defending_type in IMMUNITIES.get(move_type, set()):
            return 0.0
        if move_type in WEAKNESSES.get(defending_type, set()):
            multiplier *= 2.0
        elif move_type in RESISTS.get(defending_type, set()):
            multiplier *= 0.5
    return multiplier


def legal_actions(state: State, side_index: int) -> list[ActionOption]:
    side = _side(state, side_index)
    other = _side(state, 1 - side_index)
    active_index = int(side.active_index)
    active = side.pokemon[active_index]
    other_active = other.pokemon[int(other.active_index)]
    bench = [
        pokemon for index, pokemon in enumerate(side.pokemon[:3])
        if index != active_index and pokemon.hp > 0
    ]

    if other.force_switch and not side.force_switch:
        return [ActionOption("No Move")]
    if side.force_switch or active.hp <= 0:
        return [ActionOption(f"switch {pokemon.id}") for pokemon in bench] or [
            ActionOption("No Move")
        ]
    if other_active.hp <= 0:
        return [ActionOption("No Move")]

    choices = []
    if "mustrecharge" not in side.volatile_statuses:
        for move in active.moves:
            if move.pp <= 0 or move.disabled or move.id == "none":
                continue
            choices.append(ActionOption(move.id))
            if (
                active.item in MEGA_STONES
                and not active.mega_evolved
                and not any(pokemon.mega_evolved for pokemon in side.pokemon[:3])
            ):
                choices.append(ActionOption(f"{move.id}-mega"))
    if not side.force_trapped:
        choices.extend(ActionOption(f"switch {pokemon.id}") for pokemon in bench)
    return choices or [ActionOption("No Move")]


def engine_action(choice: str) -> str:
    if choice == "No Move":
        return "none"
    if choice.startswith("switch "):
        return choice.removeprefix("switch ")
    return choice


def _move_id(choice: str) -> str | None:
    action = engine_action(choice)
    if action == "none":
        return None
    return action.removesuffix("-mega").removesuffix("-tera")


def _side(state: State, side_index: int) -> Side:
    return state.side_one if side_index == 0 else state.side_two


def _has_living_pokemon(state: State, side_index: int) -> bool:
    return any(pokemon.hp > 0 for pokemon in _side(state, side_index).pokemon[:3])


def _side_pokemon(state: State, side_index: int, pokemon_index: int):
    return _side(state, side_index).pokemon[pokemon_index]


def _alternate_active(state: State, side_index: int, pokemon_index: int) -> State:
    first = state.side_one
    second = state.side_two
    if side_index == 0:
        first = Side(
            pokemon=state.side_one.pokemon,
            active_index=PokemonIndex(str(pokemon_index)),
        )
    else:
        second = Side(
            pokemon=state.side_two.pokemon,
            active_index=PokemonIndex(str(pokemon_index)),
        )
    return State(
        side_one=first,
        side_two=second,
        weather=state.weather,
        weather_turns_remaining=state.weather_turns_remaining,
        terrain=state.terrain,
        terrain_turns_remaining=state.terrain_turns_remaining,
        trick_room=state.trick_room,
        trick_room_turns_remaining=state.trick_room_turns_remaining,
    )


@dataclass
class Agent:

    name: str
    requires_mcts: ClassVar[bool] = False
    requires_expectiminimax: ClassVar[bool] = False
    requires_outcome_cache: ClassVar[bool] = False

    def choose_action(
        self,
        state: State,
        side_index: int,
        options: list,
        opponent_options: list,
        rng: random.Random,
    ) -> str:
        raise NotImplementedError


@dataclass
class RandomAgent(Agent):
    name: str = "random"

    def choose_action(self, state, side_index, options, opponent_options, rng) -> str:
        if not options:
            raise ValueError("Engine returned no legal actions")
        return rng.choice(options).move_choice


@dataclass
class MctsAgent(Agent):
    name: str = "mcts"
    requires_mcts: ClassVar[bool] = True

    def choose_action(self, state, side_index, options, opponent_options, rng) -> str:
        if not options:
            raise ValueError("Engine returned no legal actions")
        return max(options, key=lambda option: option.visits).move_choice


@dataclass
class ExpectiminimaxAgent(Agent):

    name: str = "expecti"
    requires_expectiminimax: ClassVar[bool] = True

    def choose_action(
        self, state, side_index, options, opponent_options, rng, expecti_result=None
    ) -> str:
        if expecti_result is None:
            raise ValueError("ExpectiminimaxAgent requires the turn's search result")
        if not expecti_result.side_one:
            raise ValueError("Expectiminimax returned no options for this agent")


        return expecti_result.side_one[0]


@dataclass
class RuleBasedAgent(Agent):

    incoming_damage_weight: float = 0.55
    switch_cost: float = 8.0
    knockout_bonus: float = 20.0
    name: str = "rules"
    requires_outcome_cache: ClassVar[bool] = True

    def _action_value(self, state, side_index, action, opponent_actions, outcome_cache=None):
        own_action = engine_action(action)
        if own_action == "none" or action.startswith("switch "):
            return (0, 0, 0.0, False, float("-inf"))
        own_side = _side(state, side_index)
        opponent_side = _side(state, 1 - side_index)
        own_hp_before = sum(p.hp for p in own_side.pokemon[:3])
        opponent_hp_before = sum(p.hp for p in opponent_side.pokemon[:3])
        opponent_active_index = int(opponent_side.active_index)
        opponent_active = opponent_side.pokemon[opponent_active_index]
        own_move = _move_id(action)
        move_type = MOVE_TYPES.get(own_move or "")
        is_super_effective = bool(
            move_type and type_multiplier(move_type, opponent_active.types) > 1.0
        )
        priority = PRIORITY.get(own_move or "", 0) > 0
        expected_values = []
        ko_probability = 0.0
        for opponent_action in opponent_actions:
            opposing_action = engine_action(opponent_action)
            actions = (own_action, opposing_action) if side_index == 0 else (
                opposing_action, own_action
            )
            outcomes = (
                outcome_cache.outcomes(*actions)
                if outcome_cache is not None
                else generate_instructions(state, *actions)
            )
            for outcome in outcomes:
                next_state = state.apply_instructions(outcome)
                after_own = sum(p.hp for p in _side(next_state, side_index).pokemon[:3])
                after_opp = sum(p.hp for p in _side(next_state, 1 - side_index).pokemon[:3])
                score = (opponent_hp_before - after_opp) - self.incoming_damage_weight * (
                    own_hp_before - after_own
                )
                probability = outcome.percentage / 100 / max(len(opponent_actions), 1)
                if not _has_living_pokemon(next_state, 1 - side_index):
                    score += self.knockout_bonus
                if opponent_active.hp > 0 and _side_pokemon(
                    next_state, 1 - side_index, opponent_active_index
                ).hp == 0:
                    ko_probability += probability
                expected_values.append(probability * score)
        ko_probability = min(ko_probability, 1.0)
        expected_score = sum(expected_values)
        return (
            int(ko_probability >= 0.999),
            ko_probability,
            int(priority and ko_probability > 0),
            is_super_effective,
            expected_score,
        )

    def _next_turn_threat(self, state, side_index, opponent_actions) -> float:
        own_side = _side(state, side_index)
        opponent_side = _side(state, 1 - side_index)
        own_active = own_side.pokemon[int(own_side.active_index)]
        opponent_active = opponent_side.pokemon[int(opponent_side.active_index)]
        best = 0.0
        for move in own_active.moves:
            for action in opponent_actions:
                opponent_move = _move_id(action)
                if opponent_move is None or action.startswith("switch "):
                    continue
                if side_index == 0:
                    first = (PRIORITY.get(move.id, 0), own_active.speed) >= (
                        PRIORITY.get(opponent_move, 0), opponent_active.speed
                    )
                    rolls, _ = calculate_damage(
                        state, move.id, opponent_move, first,
                    )
                else:
                    first = (PRIORITY.get(opponent_move, 0), opponent_active.speed) >= (
                        PRIORITY.get(move.id, 0), own_active.speed
                    )
                    _, rolls = calculate_damage(
                        state, opponent_move, move.id, first,
                    )
                if rolls:
                    best = max(best, sum(rolls) / len(rolls))
        return best

    def _switch_value(self, state, side_index, action, opponent_actions, outcome_cache=None):
        target_id = engine_action(action)
        own_side = _side(state, side_index)
        target_index = next(
            (index for index, pokemon in enumerate(own_side.pokemon[:3])
             if pokemon.id == target_id),
            None,
        )
        if target_index is None:
            return (0, 0.0, 0, False, float("-inf"))
        alternate = _alternate_active(state, side_index, target_index)
        target = own_side.pokemon[target_index]
        forced = _side(state, side_index).pokemon[
            int(_side(state, side_index).active_index)
        ].hp <= 0
        future_threat = self._next_turn_threat(alternate, side_index, opponent_actions)
        health_value = target.hp / max(target.maxhp, 1) * 30
        expected_exchange = []
        own_before = sum(p.hp for p in own_side.pokemon[:3])
        opponent_side = _side(state, 1 - side_index)
        opponent_before = sum(p.hp for p in opponent_side.pokemon[:3])
        for opponent_action in opponent_actions:
            opposing_action = engine_action(opponent_action)
            actions = (target_id, opposing_action) if side_index == 0 else (
                opposing_action, target_id
            )
            value = 0.0
            outcomes = (
                outcome_cache.outcomes(*actions)
                if outcome_cache is not None
                else generate_instructions(state, *actions)
            )
            for outcome in outcomes:
                next_state = state.apply_instructions(outcome)
                own_after = sum(p.hp for p in _side(next_state, side_index).pokemon[:3])
                opponent_after = sum(p.hp for p in _side(next_state, 1 - side_index).pokemon[:3])
                exchange = (opponent_before - opponent_after) - self.incoming_damage_weight * (
                    own_before - own_after
                )
                value += outcome.percentage / 100 * exchange
            expected_exchange.append(value)
        immediate_value = (
            sum(expected_exchange) / len(expected_exchange) if expected_exchange else 0
        )
        score = immediate_value + 0.25 * future_threat + health_value
        score -= 0 if forced else self.switch_cost
        return (0, 0.0, 0, False, score)

    def score_actions(
        self, state, side_index, options, opponent_options, outcome_cache=None
    ) -> dict[str, tuple]:
        scores = {}
        for option in options:
            action = option.move_choice
            if action.startswith("switch "):
                scores[action] = self._switch_value(
                    state, side_index, action,
                    [x.move_choice for x in opponent_options], outcome_cache,
                )
            else:
                scores[action] = self._action_value(
                    state, side_index, action,
                    [x.move_choice for x in opponent_options], outcome_cache,
                )
        return scores

    def choose_action(
        self, state, side_index, options, opponent_options, rng, outcome_cache=None
    ) -> str:
        scores = self.score_actions(
            state, side_index, options, opponent_options, outcome_cache
        )
        return max(scores, key=scores.get)


@dataclass
class HybridAgent(Agent):

    rules_weight: float = 0.35
    name: str = "hybrid"
    requires_mcts: ClassVar[bool] = True
    requires_outcome_cache: ClassVar[bool] = True

    def choose_action(
        self, state, side_index, options, opponent_options, rng, outcome_cache=None
    ) -> str:
        if not options:
            raise ValueError("Engine returned no legal actions")
        rule_scores = RuleBasedAgent().score_actions(
            state, side_index, options, opponent_options, outcome_cache
        )
        by_visits = sorted(options, key=lambda option: option.visits, reverse=True)
        by_rules = sorted(
            options,
            key=lambda option: rule_scores.get(option.move_choice, float("-inf")),
            reverse=True,
        )
        mcts_rank = {option.move_choice: rank for rank, option in enumerate(by_visits)}
        rule_rank = {option.move_choice: rank for rank, option in enumerate(by_rules)}
        return min(
            options,
            key=lambda option: mcts_rank[option.move_choice]
            + self.rules_weight * rule_rank[option.move_choice],
        ).move_choice
