"""Constructor contract for the finite-periodic Parseval analyzer."""

from __future__ import annotations

import pytest

from projectkoios.numerics.finite_periodic.numpy.transform_diagnostics import (
    NumpyFinitePeriodicParsevalAnalyzer as ParsevalAnalyzer,
)
from tests.projectkoios.numerics.finite_periodic.numpy.fixtures.fourier import (
    scalar_definition,
    zero_mode_result,
)

pytestmark = pytest.mark.unit


class TestNumpyFinitePeriodicParsevalAnalyzer:
    """Require a named, correlated pair before comparing the two energies."""

    def test_rejects_result_as_definition(self) -> None:
        """A result cannot supply the independent sample energy."""
        result = zero_mode_result()
        with pytest.raises(TypeError, match="definition must be"):
            ParsevalAnalyzer(
                definition=result,  # type: ignore[arg-type]
                transform_result=result,
            )

    def test_rejects_definition_as_result(self) -> None:
        """A sample definition cannot supply the coefficient energy."""
        definition = scalar_definition()
        with pytest.raises(TypeError, match="transform_result must be"):
            ParsevalAnalyzer(
                definition=definition,
                transform_result=definition,  # type: ignore[arg-type]
            )

    def test_rejects_different_mesh_origin(self) -> None:
        """Equal dimensions and mode counts do not establish mesh equality."""
        definition = scalar_definition()
        shifted = zero_mode_result(offset=0.0)
        with pytest.raises(ValueError, match="mesh"):
            ParsevalAnalyzer(definition=definition, transform_result=shifted)

    def test_rejects_different_matrix_size(self) -> None:
        """Equal meshes do not make a scalar and a two-by-two matrix compatible."""
        definition = scalar_definition()
        larger = zero_mode_result(matrix_size=2)
        with pytest.raises(ValueError, match="matrix size"):
            ParsevalAnalyzer(definition=definition, transform_result=larger)

    def test_rejects_unbound_action(self) -> None:
        """Reject the former empty constructor."""
        with pytest.raises(TypeError):
            ParsevalAnalyzer()  # type: ignore[call-arg]

    def test_requires_named_pair(self) -> None:
        """Reject even the first positional argument of a correlated pair."""
        definition = scalar_definition()
        result = zero_mode_result()
        with pytest.raises(TypeError):
            ParsevalAnalyzer(definition, transform_result=result)  # type: ignore[call-arg]
