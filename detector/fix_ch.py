# fix_ch.py
import onnx, numpy as np
from onnx import numpy_helper, helper
m = onnx.load("eda_gam_st.onnx")
g = m.graph
def scan(tag, vis):
    for v in vis:
        for i, d in enumerate(v.type.tensor_type.shape.dim):
            if d.dim_param: print(tag, v.name, i, d.dim_param)
scan("input", g.input); scan("output", g.output); scan("vi", g.value_info)
for n in g.node:
    for a in n.attribute:
        if "CH" in str(a): print("ATTR", n.op_type, n.name, a.name)
print("ops:", sorted({n.op_type for n in g.node}))
# fix: static input, static output, no value_info
for v in list(g.input) + list(g.output):
    for d in v.type.tensor_type.shape.dim:
        d.ClearField("dim_param")
g.input[0].type.tensor_type.shape.dim[0].dim_value = 1
g.input[0].type.tensor_type.shape.dim[1].dim_value = 88
for d in g.output[0].type.tensor_type.shape.dim:
    if d.dim_value == 0: d.dim_value = 1
del g.value_info[:]
# drop any extra graph inputs that are really initializers
inits = {i.name for i in g.initializer}
keep = [i for i in g.input if i.name not in inits]
del g.input[:]; g.input.extend(keep)
m.opset_import[0].version = 13; m.ir_version = 8
onnx.checker.check_model(m)
onnx.save(m, "eda_gam_st_v3.onnx")
import onnxruntime as ort
s = ort.InferenceSession("eda_gam_st_v3.onnx")
print(s.run(None, {s.get_inputs()[0].name: np.random.randn(1, 88).astype(np.float32)}))
