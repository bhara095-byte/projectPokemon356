from __future__ import annotations

import json
from pathlib import Path

from poke_engine import Move, Pokemon, Side


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ROSTER_PATH = REPOSITORY_ROOT / "config" / "roster.json"
MEGA_STONES = {
    "metagrossite", "charizarditex", "gyaradosite", "lucarionite",
    "scizorite", "garchompite", "gengarite",
}


PROVISIONAL_STATS = {
    "hp": 100,
    "attack": 100,
    "defense": 100,
    "special_attack": 100,
    "special_defense": 100,
    "speed": 100,
}


def load_roster(path: Path = ROSTER_PATH) -> dict[str, dict]:
    data = json.loads(path.read_text())
    return {entry["id"]: entry for entry in data["pokemon"]}


PILOT = json.loads((ROSTER_PATH.parent / "pilot.json").read_text())


def build_side(
    pokemon_ids: list[str], *, pilot=False, item_choices: dict[str, str] | None = None
) -> Side:
    if len(pokemon_ids) != 3 or len(set(pokemon_ids)) != 3:
        raise ValueError("A team must contain three distinct Pokémon IDs")

    roster = load_roster()
    item_choices = item_choices or {}
    selected = []
    mega_stones = 0
    for pokemon_id in pokemon_ids:
        try:
            entry = roster[pokemon_id]
        except KeyError as error:
            raise ValueError(f"Unknown Pokémon ID: {pokemon_id}") from error
        item = item_choices.get(pokemon_id, entry["items"][0])
        if item not in entry["items"]:
            raise ValueError(f"{item} is not a configured item for {pokemon_id}")
        mega_stones += item.replace("-", "") in MEGA_STONES
        types = tuple(entry["types"] + ["typeless"] * (2 - len(entry["types"])))
        stats = PROVISIONAL_STATS
        ability, pp = "none", [32] * 4
        if pilot:
            row = PILOT["species"][pokemon_id]

            stats = {key: 2 * base + (162 if key == "hp" else 57)
                     for key, base in zip(PROVISIONAL_STATS, row[:6])}
            ability, pp = row[6], row[7:]
        selected.append(
            Pokemon(
                id=pokemon_id.replace("-", ""),
                level=100,
                types=types,
                base_types=types,
                hp=stats["hp"],
                maxhp=stats["hp"],
                ability=ability,
                base_ability=ability,
                item=item.replace("-", ""),
                nature="serious",
                evs=(85, 85, 85, 85, 85, 85),
                attack=stats["attack"],
                defense=stats["defense"],
                special_attack=stats["special_attack"],
                special_defense=stats["special_defense"],
                speed=stats["speed"],
                moves=[
                    Move(id=move_id.replace("-", ""), pp=points)
                    for move_id, points in zip(entry["moves"], pp, strict=True)
                ],
            )
        )
    if mega_stones > 1:
        raise ValueError("A team may have at most one configured Mega Stone")
    return Side(pokemon=selected)
