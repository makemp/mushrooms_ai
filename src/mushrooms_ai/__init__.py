"""Classify wild mushrooms based on an image."""

# Runtime type checking, always on: every module under `mushrooms_ai.*` imported after
# this point gets all of its annotated functions and dataclasses checked by beartype,
# including jaxtyping tensor shapes/dtypes (e.g. `Float[Tensor, "batch 3 h w"]`).
# Must stay above any submodule import.
from jaxtyping import install_import_hook

install_import_hook("mushrooms_ai", "beartype.beartype")
