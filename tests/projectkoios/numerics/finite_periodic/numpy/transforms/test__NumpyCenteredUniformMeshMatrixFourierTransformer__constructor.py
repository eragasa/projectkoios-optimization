"""Constructor contract for the centered uniform matrix Fourier transformer."""

from __future__ import annotations

import pytest

from projectkoios.numerics.finite_periodic.numpy.transforms import (
    NumpyCenteredUniformMeshMatrixFourierTransformer as Transformer,
)
from tests.projectkoios.numerics.finite_periodic.numpy.fixtures.fourier import (
    scalar_definition,
    zero_mode_result,
)

pytestmark = pytest.mark.unit


class TestNumpyCenteredUniformMeshMatrixFourierTransformer:
    """Require a named source definition before running the forward transform."""

    def test_rejects_result_as_definition(self) -> None:
        """A complete transform is not a source definition."""
        result = zero_mode_result()
        with pytest.raises(TypeError, match="definition must be"):
            Transformer(definition=result)  # type: ignore[arg-type]

    def test_rejects_unbound_action(self) -> None:
        """Reject the former empty constructor."""
        with pytest.raises(TypeError):
            Transformer()  # type: ignore[call-arg]

    def test_requires_named_definition(self) -> None:
        """Reject an otherwise valid positional transform definition."""
        definition = scalar_definition()
        with pytest.raises(TypeError):
            Transformer(definition)  # type: ignore[call-arg]
