"""Loader and lookup for circuits.json, the hand-curated circuit data.

circuits.json holds only facts about a venue that stay true for years
(location, timezone, airports, hotel areas, transit). Anything that changes
per season (dates, sessions, grandstands, prices) is fetched live elsewhere.

Each entry is keyed by OpenF1's circuit_key, so a race from OpenF1's
/meetings endpoint can be joined to its entry here. The file covers the
circuits on the 2027 calendar.
"""

import difflib
import json
import unicodedata
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator

from gp_trip.errors import ToolInputError
from gp_trip.validate import iata_code

CIRCUITS_FILE = Path(__file__).with_name("circuits.json")

# The circuit types OpenF1 uses (checked against its 2023-2027 meetings).
CircuitType = Literal["Permanent", "Temporary - Street", "Temporary - Road"]


# ---------- models ----------
# extra="forbid": a misspelt key in circuits.json (e.g. "hotels_areas") is an
#   error instead of a silently ignored field.
# frozen=True: the loaded circuits are cached and shared by every tool call,
#   so nothing is allowed to modify them by accident.

class Airport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    iata: str = Field(description="IATA code to pass to search_flights")
    name: str
    notes: str = Field(description="Distance and how to get to the circuit")

    @field_validator("iata")
    @classmethod
    def _check_iata(cls, value: str) -> str:
        # iata_code raises a ToolInputError (meant for tool callers); Pydantic
        # only turns ValueError into a validation error, so convert it.
        try:
            return iata_code(value)
        except ToolInputError as error:
            raise ValueError(str(error)) from error


class HotelArea(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    area: str = Field(description="Place name to search hotels in, e.g. 'hotels in Marina Bay'")
    notes: str = Field(description="How guests get from this area to the circuit")


class HotelSearchAreas(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    trackside: list[HotelArea] = Field(min_length=1)
    hub: list[HotelArea] = Field(min_length=1)
    value: list[HotelArea] = Field(min_length=1)


class TransitOption(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: str
    details: str


class Circuit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    circuit_key: int = Field(description="OpenF1 circuit_key")
    circuit_short_name: str
    grand_prix_name: str
    aliases: list[str] = Field(
        default=[],
        description="Other names users type: abbreviations, former race names, circuit names",
    )
    location: str
    country_name: str
    country_code: str = Field(description="OpenF1's 3-letter country code, e.g. 'SGP'")
    circuit_type: CircuitType
    timezone: str = Field(description="IANA timezone, e.g. 'Asia/Singapore'")
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    airports: list[Airport] = Field(min_length=1, description="In order of preference; the first is the default")
    hotel_search_areas: HotelSearchAreas
    transit_options: list[TransitOption] = Field(min_length=1)
    last_verified: date | None = Field(
        description="When a person last checked this entry; null if no one has yet"
    )

    @field_validator("country_code")
    @classmethod
    def _check_country_code(cls, value: str) -> str:
        if len(value) != 3 or not value.isalpha() or not value.isupper():
            raise ValueError(f"'{value}' is not a 3-letter uppercase country code (e.g. 'GBR')")
        return value

    @field_validator("timezone")
    @classmethod
    def _check_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError(f"'{value}' is not an IANA timezone (e.g. 'Europe/London')") from error
        return value


# ---------- loading ----------

def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    """Used by json.loads. Plain json.loads keeps only the last of two equal
    keys, which would silently drop a circuit; this makes it an error instead."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key '{key}'")
        result[key] = value
    return result


def load_circuits_from(path: Path) -> dict[int, Circuit]:
    """Read and validate a circuits file. Raises ValueError naming the file and the bad entry.

    A broken circuits.json is our bug, not the caller's, so this raises a plain
    error (tests catch it) rather than a ToolError.
    """
    text = path.read_text(encoding="utf-8")
    try:
        raw_entries = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except ValueError as error:  # JSONDecodeError is a ValueError too
        raise ValueError(f"{path.name}: {error}") from error

    if not isinstance(raw_entries, dict):
        raise ValueError(f"{path.name}: the top level must be an object keyed by circuit_key")

    circuits: dict[int, Circuit] = {}
    for raw_key, raw_entry in raw_entries.items():
        try:
            circuit_key = int(raw_key)
        except ValueError as error:
            raise ValueError(f"{path.name}: key '{raw_key}' is not an OpenF1 circuit_key (a number)") from error

        if not isinstance(raw_entry, dict):
            raise ValueError(f"{path.name}: entry '{raw_key}' must be an object")

        # The key already is the circuit_key; a second copy inside could disagree.
        if "circuit_key" in raw_entry:
            raise ValueError(f"{path.name}: entry '{raw_key}' must not repeat circuit_key inside it")

        try:
            circuit = Circuit(circuit_key=circuit_key, **raw_entry)
        except ValueError as error:
            raise ValueError(f"{path.name}: entry '{raw_key}' is invalid: {error}") from error

        circuits[circuit_key] = circuit

    return circuits


@lru_cache(maxsize=1)
def load_circuits() -> dict[int, Circuit]:
    """The bundled circuits.json, read once per server process.
    server.main() calls this at startup so a broken file fails immediately."""
    return load_circuits_from(CIRCUITS_FILE)


# ---------- lookup ----------

def get_circuit_by_key(circuit_key: int, circuits: dict[int, Circuit] | None = None) -> Circuit | None:
    """For joining an OpenF1 meeting to its entry. None if we haven't curated it yet."""
    if circuits is None:
        circuits = load_circuits()
    return circuits.get(circuit_key)


def _normalise(text: str) -> str:
    """Make user input and stored names comparable.

    'São Paulo' -> 'sao paulo'   (accents removed, lowercase)
    '  Singapore  GP ' -> 'singapore grand prix'   (spaces tidied, 'GP' expanded)
    """
    # NFKD splits an accented letter into the letter plus a separate accent
    # mark ("ã" -> "a" + "~"); unicodedata.combining() identifies the marks.
    decomposed = unicodedata.normalize("NFKD", text)
    letters = []
    for character in decomposed:
        if not unicodedata.combining(character):
            letters.append(character)
    text = "".join(letters)

    text = text.lower()
    words = text.split()  # also collapses repeated spaces
    if words and words[-1] == "gp":
        words[-1] = "grand prix"
    return " ".join(words)


def _names_for(circuit: Circuit) -> list[str]:
    """Every name a user might use for this circuit, normalised."""
    names = [
        circuit.grand_prix_name,
        circuit.circuit_short_name,
        circuit.location,
        circuit.country_name,
    ]
    names.extend(circuit.aliases)

    normalised_names = []
    for name in names:
        normalised_names.append(_normalise(name))
    return normalised_names


def find_circuit(query: str, circuits: dict[int, Circuit] | None = None) -> Circuit:
    """Find a circuit by Grand Prix name, alias, circuit name, location or country.

    Matching is exact after normalising (case, accents, spaces, 'GP').
    Raises ToolInputError if nothing matches (with a "did you mean" hint when a
    name is close), or if the query matches more than one circuit (e.g. a
    country that hosts several races).
    """
    if circuits is None:
        circuits = load_circuits()

    wanted = _normalise(query)

    matches: list[Circuit] = []
    for circuit in circuits.values():
        if wanted in _names_for(circuit):
            matches.append(circuit)

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        matched_names = ", ".join(circuit.grand_prix_name for circuit in matches)
        raise ToolInputError(f"'{query}' matches more than one race: {matched_names}. Which one?")

    # No exact match: suggest the closest Grand Prix names, if any are close.
    grand_prix_names = sorted(circuit.grand_prix_name for circuit in circuits.values())
    names_by_normalised = {}
    for name in grand_prix_names:
        names_by_normalised[_normalise(name)] = name
    close = difflib.get_close_matches(wanted, list(names_by_normalised), n=3, cutoff=0.6)

    message = f"No circuit data for '{query}'."
    if close:
        suggestions = ", ".join(names_by_normalised[name] for name in close)
        message += f" Did you mean: {suggestions}?"
    message += f" Known Grands Prix: {', '.join(grand_prix_names)}."
    raise ToolInputError(message)
