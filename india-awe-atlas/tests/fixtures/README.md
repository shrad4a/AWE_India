# Test fixtures

All fixtures are **SYNTHETIC** and generated programmatically in `tests/conftest.py` (IGRA-format text, station list,
hourly profile table). They exist only to test parsers, equations and data flow. They are written to pytest temporary
directories and never enter `data/raw` or `data/processed`. No test asserts anything about real atmospheric conditions.
