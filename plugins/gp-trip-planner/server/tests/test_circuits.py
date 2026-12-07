import copy
import json

import pytest

from gp_trip import circuits
from gp_trip.errors import ToolInputError

# A minimal valid entry, used to build broken variants in the validation tests.
VALID_ENTRY = {
    "circuit_short_name": "Testville",
    "grand_prix_name": "Testville Grand Prix",
    "location": "Testville",
    "country_name": "Testland",
    "country_code": "TST",
    "circuit_type": "Permanent",
    "timezone": "Europe/London",
    "lat": 51.5,
    "lon": -0.1,
    "airports": [{"iata": "LHR", "name": "London Heathrow", "notes": "20 km"}],
    "hotel_search_areas": {
        "trackside": [{"area": "Testville", "notes": "Walk"}],
        "hub": [{"area": "Big Town", "notes": "Train, 20 min"}],
        "value": [{"area": "Far Town", "notes": "Bus, 60 min"}],
    },
    "transit_options": [{"mode": "Train", "details": "To Testville station"}],
    "last_verified": "2026-12-04",
}


def write_circuits(tmp_path, entries: dict):
    path = tmp_path / "circuits.json"
    path.write_text(json.dumps(entries))
    return path


# ---------- the bundled circuits.json ----------

def test_bundled_file_is_valid():
    loaded = circuits.load_circuits()
    assert 61 in loaded  # Singapore
    assert 2 in loaded  # Silverstone


def test_bundled_entries_have_expected_values():
    singapore = circuits.get_circuit_by_key(61)
    assert singapore.timezone == "Asia/Singapore"
    assert singapore.airports[0].iata == "SIN"

    silverstone = circuits.get_circuit_by_key(2)
    assert silverstone.circuit_type == "Permanent"
    assert silverstone.airports[0].iata == "LHR"
    assert len(silverstone.hotel_search_areas.hub) >= 1


def test_unknown_key_returns_none():
    assert circuits.get_circuit_by_key(999999) is None


# ---------- find_circuit ----------

@pytest.mark.parametrize(
    "query",
    ["Singapore Grand Prix", "singapore gp", "  Singapore GP ", "Marina Bay", "SINGAPORE"],
)
def test_find_circuit_matches_names(query):
    assert circuits.find_circuit(query).circuit_key == 61


def test_find_circuit_by_country_for_silverstone():
    assert circuits.find_circuit("United Kingdom").circuit_key == 2
    assert circuits.find_circuit("British GP").circuit_key == 2


def test_find_circuit_unknown_lists_known_races():
    with pytest.raises(ToolInputError) as error:
        circuits.find_circuit("Atlantis Grand Prix")
    message = str(error.value)
    assert "Atlantis" in message
    assert "Singapore Grand Prix" in message
    assert "British Grand Prix" in message


def test_find_circuit_ambiguous_country(tmp_path):
    miami = copy.deepcopy(VALID_ENTRY)
    miami.update(grand_prix_name="Miami Grand Prix", circuit_short_name="Miami", location="Miami",
                 country_name="United States")
    vegas = copy.deepcopy(VALID_ENTRY)
    vegas.update(grand_prix_name="Las Vegas Grand Prix", circuit_short_name="Las Vegas",
                 location="Las Vegas", country_name="United States")
    loaded = circuits.load_circuits_from(write_circuits(tmp_path, {"151": miami, "152": vegas}))

    with pytest.raises(ToolInputError, match="more than one race"):
        circuits.find_circuit("United States", loaded)
    assert circuits.find_circuit("Miami GP", loaded).circuit_key == 151


# ---------- validation of the file ----------

def test_valid_entry_loads(tmp_path):
    loaded = circuits.load_circuits_from(write_circuits(tmp_path, {"7": VALID_ENTRY}))
    assert loaded[7].circuit_key == 7
    assert loaded[7].airports[0].iata == "LHR"


def test_missing_timezone_is_rejected(tmp_path):
    entry = copy.deepcopy(VALID_ENTRY)
    del entry["timezone"]
    with pytest.raises(ValueError, match="(?s)entry '7'.*timezone"):
        circuits.load_circuits_from(write_circuits(tmp_path, {"7": entry}))


def test_bad_timezone_is_rejected(tmp_path):
    entry = copy.deepcopy(VALID_ENTRY)
    entry["timezone"] = "GMT+8"
    with pytest.raises(ValueError, match="not an IANA timezone"):
        circuits.load_circuits_from(write_circuits(tmp_path, {"7": entry}))


def test_misspelt_key_is_rejected(tmp_path):
    entry = copy.deepcopy(VALID_ENTRY)
    entry["hotels_areas"] = entry.pop("hotel_search_areas")
    with pytest.raises(ValueError, match="hotels_areas"):
        circuits.load_circuits_from(write_circuits(tmp_path, {"7": entry}))


def test_non_numeric_key_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="not an OpenF1 circuit_key"):
        circuits.load_circuits_from(write_circuits(tmp_path, {"singapore": VALID_ENTRY}))


def test_bad_iata_is_rejected(tmp_path):
    entry = copy.deepcopy(VALID_ENTRY)
    entry["airports"][0]["iata"] = "HEATHROW"
    with pytest.raises(ValueError, match="IATA"):
        circuits.load_circuits_from(write_circuits(tmp_path, {"7": entry}))


def test_empty_hotel_tier_is_rejected(tmp_path):
    entry = copy.deepcopy(VALID_ENTRY)
    entry["hotel_search_areas"]["value"] = []
    with pytest.raises(ValueError, match="value"):
        circuits.load_circuits_from(write_circuits(tmp_path, {"7": entry}))


def test_latitude_out_of_range_is_rejected(tmp_path):
    entry = copy.deepcopy(VALID_ENTRY)
    entry["lat"] = 152.07
    with pytest.raises(ValueError, match="lat"):
        circuits.load_circuits_from(write_circuits(tmp_path, {"7": entry}))


# ---------- accents, aliases and suggestions ----------

@pytest.mark.parametrize(
    "query, expected_key",
    [
        ("Sao Paulo", 14),  # data says "São Paulo"
        ("sao paulo gp", 14),
        ("Montreal", 23),  # location is "Montréal"
        ("Portimao", 147),  # location is "Portimão"
        ("Turkiye", 59),
    ],
)
def test_find_circuit_ignores_accents(query, expected_key):
    assert circuits.find_circuit(query).circuit_key == expected_key


@pytest.mark.parametrize(
    "query, expected_key",
    [
        ("Abu Dhabi", 70),
        ("UAE", 70),
        ("UK", 2),
        ("Great Britain", 2),
        ("Mexico City Grand Prix", 65),  # the race's name in 2026
        ("Brazilian GP", 14),
        ("COTA", 9),
    ],
)
def test_find_circuit_uses_aliases(query, expected_key):
    assert circuits.find_circuit(query).circuit_key == expected_key


def test_usa_is_ambiguous_between_three_races():
    with pytest.raises(ToolInputError) as error:
        circuits.find_circuit("USA")
    message = str(error.value)
    assert "Miami Grand Prix" in message
    assert "United States Grand Prix" in message
    assert "Las Vegas Grand Prix" in message


def test_not_found_suggests_close_names():
    with pytest.raises(ToolInputError, match="Did you mean: Singapore Grand Prix"):
        circuits.find_circuit("Singapor Grand Prix")


def test_not_found_without_close_names_has_no_suggestion():
    with pytest.raises(ToolInputError) as error:
        circuits.find_circuit("Atlantis")
    assert "Did you mean" not in str(error.value)


# ---------- integrity of every bundled entry ----------

# Names that several circuits deliberately share: the USA hosts three races.
SHARED_NAMES = {"united states", "usa", "us"}


def test_every_grand_prix_name_finds_its_own_circuit():
    for circuit_key, circuit in circuits.load_circuits().items():
        found = circuits.find_circuit(circuit.grand_prix_name)
        assert found.circuit_key == circuit_key, circuit.grand_prix_name


def test_names_are_unique_across_circuits():
    keys_by_name: dict[str, set[int]] = {}
    for circuit_key, circuit in circuits.load_circuits().items():
        for name in circuits._names_for(circuit):
            keys_by_name.setdefault(name, set()).add(circuit_key)

    for name, keys in keys_by_name.items():
        if name in SHARED_NAMES:
            continue
        assert len(keys) == 1, f"'{name}' is used by circuits {sorted(keys)}"


def test_get_circuit_by_key_accepts_injected_circuits(tmp_path):
    loaded = circuits.load_circuits_from(write_circuits(tmp_path, {"7": VALID_ENTRY}))
    assert circuits.get_circuit_by_key(7, loaded).grand_prix_name == "Testville Grand Prix"
    assert circuits.get_circuit_by_key(61, loaded) is None


def test_loaded_circuits_cannot_be_modified():
    singapore = circuits.get_circuit_by_key(61)
    with pytest.raises(ValueError):
        singapore.timezone = "Europe/London"


# ---------- robustness of the loader ----------

def test_duplicate_circuit_keys_are_rejected(tmp_path):
    path = tmp_path / "circuits.json"
    entry_json = json.dumps(VALID_ENTRY)
    # Written by hand: a Python dict can't hold the same key twice.
    path.write_text('{"7": ' + entry_json + ', "7": ' + entry_json + "}")
    with pytest.raises(ValueError, match="circuits.json: duplicate key '7'"):
        circuits.load_circuits_from(path)


def test_json_syntax_error_names_the_file(tmp_path):
    path = tmp_path / "circuits.json"
    path.write_text('{"7": {"timezone": }')
    with pytest.raises(ValueError, match="^circuits.json: "):
        circuits.load_circuits_from(path)


def test_circuit_key_inside_entry_is_rejected(tmp_path):
    entry = copy.deepcopy(VALID_ENTRY)
    entry["circuit_key"] = 8
    with pytest.raises(ValueError, match="must not repeat circuit_key"):
        circuits.load_circuits_from(write_circuits(tmp_path, {"7": entry}))


def test_non_object_entry_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="entry '7' must be an object"):
        circuits.load_circuits_from(write_circuits(tmp_path, {"7": ["not", "an", "object"]}))


def test_unknown_circuit_type_is_rejected(tmp_path):
    entry = copy.deepcopy(VALID_ENTRY)
    entry["circuit_type"] = "Street Circuit"
    with pytest.raises(ValueError, match="circuit_type"):
        circuits.load_circuits_from(write_circuits(tmp_path, {"7": entry}))


def test_bad_country_code_is_rejected(tmp_path):
    entry = copy.deepcopy(VALID_ENTRY)
    entry["country_code"] = "Singapore/SGP"
    with pytest.raises(ValueError, match="country code"):
        circuits.load_circuits_from(write_circuits(tmp_path, {"7": entry}))


def test_last_verified_may_be_null(tmp_path):
    entry = copy.deepcopy(VALID_ENTRY)
    entry["last_verified"] = None
    loaded = circuits.load_circuits_from(write_circuits(tmp_path, {"7": entry}))
    assert loaded[7].last_verified is None
