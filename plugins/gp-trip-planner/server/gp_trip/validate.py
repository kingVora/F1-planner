"""Shared input normalisation for tool arguments."""

from gp_trip.errors import ToolInputError


def _three_letter_code(code: str, kind: str) -> str:
    code = code.strip().upper()
    if len(code) != 3 or not code.isalpha():
        raise ToolInputError(f"'{code}' is not a 3-letter {kind}")
    return code


def currency_code(code: str) -> str:
    return _three_letter_code(code, "ISO 4217 currency code")


def iata_code(code: str) -> str:
    return _three_letter_code(code, "IATA airport code")
