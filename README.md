# flow-props

Python tool suite to extract flow properties from CFD data, such as boundary layer thickness, entropy layer thickness and the shock.

[![Test](https://github.com/hypersonic-aero/flow-props/actions/workflows/test.yml/badge.svg)](https://github.com/hypersonic-aero/flow-props/actions/workflows/test.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23004383.svg)](https://doi.org/10.5281/zenodo.23004383)
[![PyPI](https://img.shields.io/pypi/v/flow-props)](https://pypi.org/project/flow-props/)
[![Docs](https://img.shields.io/badge/docs-zensical-blue)](https://hypersonic-aero.github.io/flow-props/)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-≥3.11-blue.svg)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

## Install

```bash
pip install flow-props
```

To upgrade an existing installation:

```bash
pip install --upgrade flow-props
```

## Quick Start

Every calculation is a command group (`bl`, `entropy-layer`, `profiles`, `shock`):

```bash
flow-props bl init     # writes bl.toml, every key documented
flow-props bl run      # reads bl.toml
flow-props shock init  # shock curve of a solution (for grid-generator's [shock] curve)
flow-props shock run
```

`flow-props -v <calculation> run` adds debug output.

## Documentation

Full documentation: https://hypersonic-aero.github.io/flow-props

## Testing

Run the ruff check and pytest check in the project root:

```bash
ruff check
pytest --cov
```

## Documentation

Full documentation: https://hypersonic-aero.github.io/flow-props

## Code Style

This project follows established Python community conventions so that
contributors can focus on the physics rather than inventing formatting rules.

| Convention | What it covers | Reference |
|---|---|---|
| [PEP 8](https://peps.python.org/pep-0008/) | Code formatting, naming, whitespace | Python standard style guide |
| [PEP 257](https://peps.python.org/pep-0257/) | Docstring structure (triple-quoted, imperative mood) | Python standard docstring conventions |
| [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) | Docstring sections (`Args`, `Returns`, `Raises`) | Google Python style guide |
| [Ruff](https://docs.astral.sh/ruff/) | Automated linting and formatting | Enforces PEP 8 compliance automatically |
| [typing / TYPE_CHECKING](https://docs.python.org/3/library/typing.html#typing.TYPE_CHECKING) | Type hints for IDE support and static analysis | Python standard library |

## Versioning & Releasing

This project uses [Semantic Versioning](https://semver.org/) (`vMAJOR.MINOR.PATCH`):

- **MAJOR** (`v1.0.0`, `v2.0.0`): Breaking API changes
- **MINOR** (`v0.3.0`, `v0.4.0`): New features, backward-compatible
- **PATCH** (`v0.3.1`, `v0.3.2`): Bug fixes, minor corrections

To publish a new version to [PyPI](https://pypi.org/project/flow-props/):

1. Commit and push to `main`
2. Tag and push:
   ```bash
   git tag -a vMAJOR.MINOR.PATCH -m "Release vMAJOR.MINOR.PATCH"
   git push origin vMAJOR.MINOR.PATCH
   ```

The GitHub Actions workflow will automatically build and publish to PyPI via Trusted Publishing.

## License

GNU General Public License v3.0 or later. See [LICENSE](LICENSE) for the
complete license terms.
