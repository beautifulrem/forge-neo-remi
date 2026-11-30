"""``linear_input_act`` (the Qwen-Image-2.1 SwiGLU / MOSS-Image SITU MLP down
projection) stays inside a torch.compile graph unless it runs a Comfy Kitchen
kernel: the whole function used to be ``torch.compiler.disable``d, which split
every compiled Qwen-Image-2.1 block into three graphs around an eager MLP and
left the per-block preset with nothing to fuse (1.00x, bit-identical output)."""

import pytest
import torch

import backend.operations  # noqa: F401  (loads the operations <-> mixed-precision cycle in order)
from backend import operations_mixed_precision as omp


class _MLP(torch.nn.Module):
    def __init__(self, act):
        super().__init__()
        self.act = act
        self.gate_up = torch.nn.Linear(16, 64, bias=False)
        self.out = torch.nn.Linear(32, 16, bias=False)

    def forward(self, x):
        return omp.linear_input_act(self.out, self.gate_up(x), self.act)


@pytest.mark.parametrize("act", ["swiglu", "situ"])
def test_plain_weights_trace_into_one_graph(act):
    torch.manual_seed(0)
    mlp = _MLP(act).eval()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    with torch.no_grad():
        torch.compile(mlp, backend=backend, fullgraph=True)(torch.randn(2, 5, 16))
    assert len(graphs) == 1
    linears = [n for n in graphs[0].graph.nodes if n.op == "call_function" and "linear" in str(n.target)]
    assert len(linears) == 2, "the down projection and its activation belong to the compiled graph"


@pytest.mark.parametrize("scale", [0.5, "tensor", None])
def test_residual_and_eager_result_unchanged(scale):
    torch.manual_seed(0)
    mlp = _MLP("swiglu").eval()
    x, residual = torch.randn(2, 5, 16), torch.randn(2, 5, 16)
    residual_scale = torch.full((16,), 0.5) if scale == "tensor" else scale
    factor = 1.0 if scale is None else 0.5

    def fn(x, residual):
        return omp.linear_input_act(mlp.out, mlp.gate_up(x), "swiglu", residual=residual, residual_scale=residual_scale)

    with torch.no_grad():
        gate, up = mlp.gate_up(x).chunk(2, dim=-1)
        expected = residual + factor * mlp.out(torch.nn.functional.silu(gate) * up)
        torch.testing.assert_close(fn(x, residual), expected)
        torch.testing.assert_close(torch.compile(fn, backend="eager", fullgraph=True)(x, residual), expected)


def test_comfy_kitchen_kernels_stay_outside_the_graph(monkeypatch):
    """The fused INT8 / fp16-accumulation kernels are not traceable: that helper
    stays compiler-disabled, and a compiled call that wants a kernel runs it
    eagerly (outside the graph) instead of the plain path."""
    assert getattr(omp._linear_input_act_kernels, "_torchdynamo_disable", False)
    calls = []

    @torch.compiler.disable
    def fake_kernels(linear, x, input_act, *args):
        calls.append((input_act, torch.compiler.is_compiling()))
        return torch.zeros(*x.shape[:-1], linear.out_features)

    monkeypatch.setattr(omp, "_linear_input_act_kernels", fake_kernels)
    monkeypatch.setattr(omp, "_fp16_kernel_wanted", lambda linear, x: True)
    mlp = _MLP("swiglu").eval()
    with torch.no_grad():
        out = torch.compile(mlp, backend="eager")(torch.randn(2, 5, 16))
    assert calls == [("swiglu", False)]
    assert torch.count_nonzero(out) == 0
