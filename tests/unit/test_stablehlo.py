"""Unit tests for StableHLO dialect exporter (Priority 63)."""

from xlaxiom.model import InputSpec, Node, Workload
from xlaxiom.stablehlo import export_stablehlo, verify_stablehlo_roundtrip


def test_export_stablehlo_elementwise() -> None:
    workload = Workload(
        identifier="elementwise-test",
        seed=1,
        inputs=(
            InputSpec("x", shape=(4, 16), dtype="float32"),
            InputSpec("y", shape=(4, 16), dtype="float32"),
        ),
        nodes=(
            Node(op="add", inputs=("x", "y"), output="sum"),
            Node(op="exp", inputs=("sum",), output="exp_out"),
            Node(op="square", inputs=("exp_out",), output="sq_out"),
        ),
        outputs=("sq_out",),
    )

    mlir = export_stablehlo(workload)
    assert "module @xlaxiom" in mlir
    assert (
        "func.func @main(%arg0: tensor<4x16xf32>, %arg1: tensor<4x16xf32>) -> tensor<4x16xf32>"
        in mlir
    )
    assert "%sum = stablehlo.add %arg0, %arg1 : tensor<4x16xf32>" in mlir
    assert "%exp_out = stablehlo.exponential %sum : tensor<4x16xf32>" in mlir
    assert "%sq_out = stablehlo.multiply %exp_out, %exp_out : tensor<4x16xf32>" in mlir
    assert "custom_call" not in mlir
    assert "return %sq_out : tensor<4x16xf32>" in mlir


def test_export_stablehlo_matmul_reshape_and_transpose() -> None:
    workload = Workload(
        identifier="matmul-transpose-test",
        seed=2,
        inputs=(
            InputSpec("a", shape=(2, 4), dtype="float32"),
            InputSpec("b", shape=(4, 8), dtype="float32"),
        ),
        nodes=(
            Node(op="matmul", inputs=("a", "b"), output="c"),
            Node(op="transpose", inputs=("c",), output="c_t", params={"axes": [1, 0]}),
            Node(op="transpose", inputs=("c_t",), output="c_rev"),
            Node(op="reshape", inputs=("c_rev",), output="c_flat", params={"shape": [16]}),
        ),
        outputs=("c_flat",),
    )

    mlir = export_stablehlo(workload)
    assert "stablehlo.dot_general" in mlir
    assert "contracting_dims = [1] x [0]" in mlir
    expected_t = (
        "%c_t = stablehlo.transpose %c, dims = [1, 0] : (tensor<2x8xf32>) -> tensor<8x2xf32>"
    )
    expected_rev = (
        "%c_rev = stablehlo.transpose %c_t, dims = [1, 0] : (tensor<8x2xf32>) -> tensor<2x8xf32>"
    )
    assert expected_t in mlir
    assert expected_rev in mlir
    assert "stablehlo.reshape" in mlir
    assert "custom_call" not in mlir
    assert "return %c_flat : tensor<16xf32>" in mlir


def test_export_stablehlo_reduce_all_combiners() -> None:
    workload = Workload(
        identifier="reduce-test",
        seed=3,
        inputs=(InputSpec("x", shape=(8, 16), dtype="float32"),),
        nodes=(
            Node(op="sum", inputs=("x",), output="total"),
            Node(op="prod", inputs=("x",), output="prod_row", params={"axis": 1}),
            Node(op="max", inputs=("x",), output="max_col", params={"axis": -2}),
            Node(op="min", inputs=("x",), output="min_all", params={"keepdims": True}),
        ),
        outputs=("total", "prod_row", "max_col", "min_all"),
    )

    mlir = export_stablehlo(workload)
    assert mlir.count("stablehlo.reduce(") == 4
    assert "across dimensions = [0, 1] : (tensor<8x16xf32>) -> tensor<f32>" in mlir
    assert "across dimensions = [1] : (tensor<8x16xf32>) -> tensor<8xf32>" in mlir
    assert "across dimensions = [0] : (tensor<8x16xf32>) -> tensor<16xf32>" in mlir
    assert (
        "%min_all = stablehlo.reshape %min_all_reduced : (tensor<f32>) -> tensor<1x1xf32>" in mlir
    )
    assert "%red = stablehlo.add %arg_a, %arg_b : tensor<f32>" in mlir
    assert "%red = stablehlo.multiply %arg_a, %arg_b : tensor<f32>" in mlir
    assert "%red = stablehlo.maximum %arg_a, %arg_b : tensor<f32>" in mlir
    assert "%red = stablehlo.minimum %arg_a, %arg_b : tensor<f32>" in mlir
    assert "reducer(%arg_a: tensor<f32>, %arg_b: tensor<f32>)" in mlir
    assert "stablehlo.return" in mlir
    assert "custom_call" not in mlir

    audit = verify_stablehlo_roundtrip(workload)
    assert audit["verified"] is True
    assert audit["ssa_count"] == 5
