# Changelog

All notable changes to this project will be documented in this file.

The CHANGELOG is powered by [Commitizen](https://commitizen-tools.github.io/commitizen/).

## v2.1.1 (2026-12-10)

### Fix

- lock matplotlib releases with Python 3.14 and 3.15 wheels
- build the denominator from a Poly as a list of floats

## v2.1.0 (2026-10-26)

### Feat

- minimal realisation (staircase), tol, relative rationalisation; ty instead of mypy (#9)

## v2.0.0 (2026-10-26)

### BREAKING CHANGE

- requires-python is now >=3.11 (Python 3.10 reached end of life in October 2026).

### Feat

- numerical tf2ss implementation verified by round-trip tests (#4)

### Fix

- **deps**: upgrade vulnerable dependencies and require Python 3.11 (#7)
- **base**: correct symbolic tf2ss realisation + edge-case tests (#6)

## v1.2.0 (2025-05-30)

### Feat

- **timeresp**: try using slycot if available (cudos to Windows user with Forran compiler)

## v1.1.4 (2025-05-29)

### Fix

- **base**: improved numerical stability of the solution by rounding floats to 14 decimal places
- **base**: trimming of numerator is aware of which redundant dimension was introduced by _common_den()

## v1.1.3 (2025-05-29)

### Fix

- **base**: wrong numerator trimming axis

## v1.1.2 (2025-05-29)

### Fix

- problem with module being mistaken for function

## v1.1.1 (2025-05-29)

### Fix

- **tf2ss**: clarify for PyLance that we explort function from module

## v1.1.0 (2025-05-29)

### Feat

- **timeresp**: add lsim conventional wrapper

## v1.0.6 (2025-05-29)

### Fix

- **ci**: i beg this is the last one

## v1.0.5 (2025-05-29)

### Fix

- add twine to dev deps

## v1.0.4 (2025-05-29)

### Fix

- upgrade of twine

## v1.0.3 (2025-05-29)

### Fix

- **pyproject**: try tu upgrade twine
- **pyproject**: use compatible hatchling version <https://github.com/astral-sh/rye/issues/1446>

## v1.0.2 (2025-05-29)

### Fix

- **workflows**: remove ci build and fix inf. loop
- mypy violations

## v1.0.1 (2025-05-29)

### Fix

- version bumping and CHANGELOG keeping tools
- **pyproject**: fix section with deps from uv autogen to supported

## v1.0.0 (2025-05-29)

### Feat

- implement tf2ss conversion and time response functionalities
- add initial project structure with .gitignore, pre-commit configuration, contributing guidelines, license, README, and project metadata
