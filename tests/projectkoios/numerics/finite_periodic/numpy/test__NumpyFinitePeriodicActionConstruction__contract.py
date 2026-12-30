"""Verify input rejection at construction, before any Fourier action runs."""

from __future__ import annotations

import numpy as np
import pytest

from projectkoios.numerics.finite_periodic.meshes import CenteredUniformMesh
from projectkoios.numerics.finite_periodic.numpy.matrix_series import (
    NumpyFiniteFourierMatrixSeries,
)
from projectkoios.numerics.finite_periodic.numpy.tensor_product_evaluation import (
    NumpyTensorProductFourierMatrixEvaluationDefinition as TensorDefinition,
)
from projectkoios.numerics.finite_periodic.numpy.tensor_product_evaluation import (
    NumpyTensorProductFourierMatrixSeriesEvaluator as TensorEvaluator,
)
from projectkoios.numerics.finite_periodic.numpy.transform_diagnostics import (
    NumpyCenteredUniformMeshHermiticityAnalyzer as HermiticityAnalyzer,
)
from projectkoios.numerics.finite_periodic.numpy.transform_diagnostics import (
    NumpyFinitePeriodicParsevalAnalyzer as ParsevalAnalyzer,
)
from projectkoios.numerics.finite_periodic.numpy.transforms import (
    NumpyCenteredUniformMeshMatrixFourierTransformDefinition as TransformDefinition,
)
from projectkoios.numerics.finite_periodic.numpy.transforms import (
    NumpyCenteredUniformMeshMatrixFourierTransformer as Transformer,
)
from projectkoios.numerics.finite_periodic.numpy.transforms import (
    NumpyCenteredUniformMeshMatrixFourierTransformResult as TransformResult,
)

pytestmark = pytest.mark.unit


def _definition() -> TransformDefinition:
    """Provide a common source for input correlation tests.

    Returns
    -------
    TransformDefinition
        One scalar sample at the origin.
    """
    return TransformDefinition.from_array(
        CenteredUniformMesh(dimension=1, size=1, offsets=(0.5,)),
        np.ones((1, 1, 1), dtype=np.complex128),
    )


def _result(*, offset: float = 0.5, matrix_size: int = 1) -> TransformResult:
    """Declare a complete zero-mode series independently of the transformer.

    Parameters
    ----------
    offset
        Mesh offset to vary the origin while retaining the same mode inventory.
    matrix_size
        Dimension of the square coefficient at the single mode.

    Returns
    -------
    TransformResult
        A valid result even when its mesh or matrix size differs from the sample.
    """
    return TransformResult(
        mesh=CenteredUniformMesh(dimension=1, size=1, offsets=(offset,)),
        series=NumpyFiniteFourierMatrixSeries.from_arrays(
            1,
            np.array([[0]], dtype=np.int64),
            np.ones((1, matrix_size, matrix_size), dtype=np.complex128),
        ),
        backend_identifier="test.declared.zero_mode",
        backend_version="1",
    )


class TestNumpyFinitePeriodicActionConstruction:
    """Require each action to bind valid, correctly named inputs immediately."""

    def test_transformer_rejects_result_as_definition(self) -> None:
        """A complete transform is not a source definition."""
        result = _result()
        with pytest.raises(TypeError, match="definition must be"):
            Transformer(definition=result)  # type: ignore[arg-type]

    def test_tensor_evaluator_rejects_transform_definition(self) -> None:
        """A forward transform definition does not define evaluation axes."""
        definition = _definition()
        with pytest.raises(TypeError, match="definition must be"):
            TensorEvaluator(definition=definition)  # type: ignore[arg-type]

    def test_parseval_rejects_result_as_definition(self) -> None:
        """A result cannot supply the independent sample energy."""
        result = _result()
        with pytest.raises(TypeError, match="definition must be"):
            ParsevalAnalyzer(
                definition=result,  # type: ignore[arg-type]
                transform_result=result,
            )

    def test_parseval_rejects_definition_as_result(self) -> None:
        """A sample definition cannot supply the coefficient energy."""
        definition = _definition()
        with pytest.raises(TypeError, match="transform_result must be"):
            ParsevalAnalyzer(
                definition=definition,
                transform_result=definition,  # type: ignore[arg-type]
            )

    def test_hermiticity_rejects_definition_as_result(self) -> None:
        """Hermiticity needs coefficients, not a sample definition."""
        definition = _definition()
        with pytest.raises(TypeError, match="transform_result must be"):
            HermiticityAnalyzer(transform_result=definition)  # type: ignore[arg-type]

    def test_parseval_rejects_different_mesh_origin(self) -> None:
        """Equal dimensions and mode counts do not establish mesh equality."""
        definition = _definition()
        shifted = _result(offset=0.0)
        with pytest.raises(ValueError, match="mesh"):
            ParsevalAnalyzer(definition=definition, transform_result=shifted)

    def test_parseval_rejects_different_matrix_size(self) -> None:
        """Equal meshes do not make a scalar and a two-by-two matrix compatible."""
        definition = _definition()
        larger = _result(matrix_size=2)
        with pytest.raises(ValueError, match="matrix size"):
            ParsevalAnalyzer(definition=definition, transform_result=larger)

    @pytest.mark.parametrize(
        "action",
        [Transformer, TensorEvaluator, ParsevalAnalyzer, HermiticityAnalyzer],
        ids=["transform", "tensor-evaluation", "parseval", "hermiticity"],
    )
    def test_rejects_unbound_action(
        self,
        *,
        action: type[
            Transformer | TensorEvaluator | ParsevalAnalyzer | HermiticityAnalyzer
        ],
    ) -> None:
        """Reject the former empty constructor.

        Parameters
        ----------
        action
            Public action class that requires inputs before execution.
        """
        with pytest.raises(TypeError):
            action()  # type: ignore[call-arg]

    def test_transformer_requires_named_definition(self) -> None:
        """Reject an otherwise valid positional transform definition."""
        definition = _definition()
        with pytest.raises(TypeError):
            Transformer(definition)  # type: ignore[call-arg]

    def test_tensor_evaluator_requires_named_definition(self) -> None:
        """Reject an otherwise valid positional tensor-grid definition."""
        result = _result()
        definition = TensorDefinition.from_arrays(
            source_mesh=result.mesh,
            series=result.series,
            coordinate_axes=(np.array([0.0], dtype=np.float64),),
        )
        with pytest.raises(TypeError):
            TensorEvaluator(definition)  # type: ignore[call-arg]

    def test_parseval_requires_named_pair(self) -> None:
        """Reject even the first positional argument of a correlated pair."""
        definition = _definition()
        result = _result()
        with pytest.raises(TypeError):
            ParsevalAnalyzer(definition, transform_result=result)  # type: ignore[call-arg]

    def test_hermiticity_requires_named_result(self) -> None:
        """Reject an otherwise valid positional transform result."""
        result = _result()
        with pytest.raises(TypeError):
            HermiticityAnalyzer(result)  # type: ignore[call-arg]
