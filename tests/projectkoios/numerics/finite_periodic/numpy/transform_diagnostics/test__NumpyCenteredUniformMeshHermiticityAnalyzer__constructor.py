"""Constructor contract for the centered uniform mesh Hermiticity analyzer."""

from __future__ import annotations

import pytest

from projectkoios.numerics.finite_periodic.numpy.transform_diagnostics import (
    NumpyCenteredUniformMeshHermiticityAnalyzer as HermiticityAnalyzer,
)
from tests.projectkoios.numerics.finite_periodic.numpy.fixtures.fourier import (
    scalar_definition,
    zero_mode_result,
)

pytestmark = pytest.mark.unit


class TestNumpyCenteredUniformMeshHermiticityAnalyzer:
    """Require a named transform result before comparing mode partners."""

    def test_rejects_definition_as_result(self) -> None:
        """Hermiticity needs coefficients, not a sample definition."""
        definition = scalar_definition()
        with pytest.raises(TypeError, match="transform_result must be"):
            HermiticityAnalyzer(transform_result=definition)  # type: ignore[arg-type]

    def test_rejects_unbound_action(self) -> None:
        """Reject the former empty constructor."""
        with pytest.raises(TypeError):
            HermiticityAnalyzer()  # type: ignore[call-arg]

    def test_requires_named_result(self) -> None:
        """Reject an otherwise valid positional transform result."""
        result = zero_mode_result()
        with pytest.raises(TypeError):
            HermiticityAnalyzer(result)  # type: ignore[call-arg]
