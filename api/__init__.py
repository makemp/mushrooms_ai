"""HTTP API serving the mushroom classifier."""

# Runtime type checking, always on (see mushrooms_ai/__init__.py). Must stay above any
# submodule import.
from jaxtyping import install_import_hook

install_import_hook("api", "beartype.beartype")
