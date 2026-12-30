"""Small independent records for finite-periodic action constructor tests."""

from __future__ import annotations

import numpy as np

from projectkoios.numerics.finite_periodic.meshes import CenteredUniformMesh
from projectkoios.numerics.finite_periodic.numpy.matrix_series import (
    NumpyFiniteFourierMatrixSeries,
)
from projectkoios.numerics.finite_periodic.numpy.transforms import (
    NumpyCenteredUniformMeshMatrixFourierTransformDefinition,
    NumpyCenteredUniformMeshMatrixFourierTransformResult,
)


def scalar_definition() -> NumpyCenteredUniformMeshMatrixFourierTransformDefinition:
    """Provide a common source for input correlation tests.

    Returns
    -------
    NumpyCenteredUniformMeshMatrixFourierTransformDefinition
        One scalar sample at the origin.
    """
    return NumpyCenteredUniformMeshMatrixFourierTransformDefinition.from_array(
        CenteredUniformMesh(dimension=1, size=1, offsets=(0.5,)),
        np.ones((1, 1, 1), dtype=np.complex128),
    )


def zero_mode_result(
    *, offset: float = 0.5, matrix_size: int = 1
) -> NumpyCenteredUniformMeshMatrixFourierTransformResult:
    """Declare a complete zero-mode series independently of the transformer.

    Parameters
    ----------
    offset
        Mesh offset to vary the origin while retaining the same mode inventory.
    matrix_size
        Dimension of the square coefficient at the single mode.

    Returns
    -------
    NumpyCenteredUniformMeshMatrixFourierTransformResult
        A valid result even when its mesh or matrix size differs from the sample.
    """
    return NumpyCenteredUniformMeshMatrixFourierTransformResult(
        mesh=CenteredUniformMesh(dimension=1, size=1, offsets=(offset,)),
        series=NumpyFiniteFourierMatrixSeries.from_arrays(
            1,
            np.array([[0]], dtype=np.int64),
            np.ones((1, matrix_size, matrix_size), dtype=np.complex128),
        ),
        backend_identifier="test.declared.zero_mode",
        backend_version="1",
    )
