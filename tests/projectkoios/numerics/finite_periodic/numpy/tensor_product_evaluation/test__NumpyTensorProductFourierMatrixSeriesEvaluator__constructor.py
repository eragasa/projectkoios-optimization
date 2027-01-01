"""Constructor contract for the tensor-product matrix series evaluator."""

from __future__ import annotations

import numpy as np
import pytest

from projectkoios.numerics.finite_periodic.numpy.tensor_product_evaluation import (
    NumpyTensorProductFourierMatrixEvaluationDefinition as TensorDefinition,
)
from projectkoios.numerics.finite_periodic.numpy.tensor_product_evaluation import (
    NumpyTensorProductFourierMatrixSeriesEvaluator as TensorEvaluator,
)
from tests.projectkoios.numerics.finite_periodic.numpy.fixtures.fourier import (
    scalar_definition,
    zero_mode_result,
)

pytestmark = pytest.mark.unit


class TestNumpyTensorProductFourierMatrixSeriesEvaluator:
    """Require a named tensor-grid definition before evaluating a series."""

    def test_rejects_transform_definition(self) -> None:
        """A forward transform definition does not define evaluation axes."""
        definition = scalar_definition()
        with pytest.raises(TypeError, match="definition must be"):
            TensorEvaluator(definition=definition)  # type: ignore[arg-type]

    def test_rejects_unbound_action(self) -> None:
        """Reject the former empty constructor."""
        with pytest.raises(TypeError):
            TensorEvaluator()  # type: ignore[call-arg]

    def test_requires_named_definition(self) -> None:
        """Reject an otherwise valid positional tensor-grid definition."""
        result = zero_mode_result()
        definition = TensorDefinition.from_arrays(
            source_mesh=result.mesh,
            series=result.series,
            coordinate_axes=(np.array([0.0], dtype=np.float64),),
        )
        with pytest.raises(TypeError):
            TensorEvaluator(definition)  # type: ignore[call-arg]
