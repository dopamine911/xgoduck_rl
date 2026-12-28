"""Put an exported ONNX policy's actor into a training checkpoint, to continue training from it.

  python docker/rocm/onnx_to_ckpt.py <policy.onnx> <template.pt> <out.pt>
The ONNX graph must be the exporter's actor (Sub mean, Div std, then Gemm/Elu layers named mlp.N). The template
checkpoint (same network sizes) supplies everything else: critic, exploration std, optimizer state, iteration.
The actor's input normaliser is set to the ONNX mean and std (rsl_rl divides by std + eps with eps 0.01, and
the exporter bakes in std + eps, so std = Div - 0.01; var = std^2; the running count is kept, so training keeps
adapting it slowly). Check the result with verify_onnx.py against the same ONNX file.
"""

import sys

import onnx
import torch
from onnx import numpy_helper

src, template, out = sys.argv[1:4]
m = onnx.load(src)
init = {i.name: torch.tensor(numpy_helper.to_array(i).copy()) for i in m.graph.initializer}
sd = torch.load(template, map_location="cpu", weights_only=False)
actor = sd["actor_state_dict"]
mean = std = None
for n in m.graph.node:
    if n.op_type == "Sub":
        mean = init[n.input[1]]
    elif n.op_type == "Div":
        std = init[n.input[1]]
assert mean is not None and std is not None, "no Sub/Div normaliser in the ONNX graph"
changed = []
for name, t in init.items():
    if name.startswith("mlp.") and name in actor:
        assert actor[name].shape == t.shape, f"{name}: template {tuple(actor[name].shape)}, onnx {tuple(t.shape)}"
        actor[name] = t.to(actor[name].dtype)
        changed.append(name)
assert len(changed) == 8, f"expected 8 mlp tensors, replaced {changed}"
shape = actor["obs_normalizer._mean"].shape
actor["obs_normalizer._mean"] = mean.reshape(shape).to(actor["obs_normalizer._mean"].dtype)
EPS = 1e-2  # rsl_rl EmpiricalNormalization default; the ONNX Div holds std + eps
std = (std - EPS).clamp(min=0.0)
actor["obs_normalizer._std"] = std.reshape(shape).to(actor["obs_normalizer._std"].dtype)
actor["obs_normalizer._var"] = (std.reshape(shape) ** 2).to(actor["obs_normalizer._var"].dtype)
meta = {p.key: p.value for p in m.metadata_props}
sd.setdefault("infos", {})
if isinstance(sd["infos"], dict):
    sd["infos"]["actor_from_onnx"] = {"file": src, "run_path": meta.get("run_path", "")}
torch.save(sd, out)
print(f"wrote {out}: actor {', '.join(changed)} + normaliser from {src}; critic, std, optimizer, iter "
      f"{sd.get('iter')} from {template}")
