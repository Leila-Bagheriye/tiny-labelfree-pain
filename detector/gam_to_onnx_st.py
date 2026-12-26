# gam_to_onnx_st.py  — ST-compatible GAM (no Gather/Cast, static shapes)
import json, numpy as np, onnx, onnxruntime as ort
from onnx import helper as h, TensorProto as T, numpy_helper as nh
J = json.load(open("gam13_table.json"))
E = np.array([e[1:-1] for e in J["edges"]], np.float32)   # k x 7 inner edges
W = np.array(J["table"], np.float32)                      # k x 8
k = len(E)
base = W[:, 0][None, :].astype(np.float32)               # 1 x k
delta = np.diff(W, axis=1).astype(np.float32)             # k x 7 step heights
inits = [nh.from_array(E, "edges"), nh.from_array(delta, "delta"), nh.from_array(base, "base"),
         nh.from_array(np.array([J["bias"]], np.float32), "bias"),
         nh.from_array(np.array([1, k, 1], np.int64), "shp"),
         nh.from_array(np.array([1e6], np.float32), "gain"),
         nh.from_array(np.array(0, np.float32), "lo"), nh.from_array(np.array(1, np.float32), "hi"),
         nh.from_array(np.array([2], np.int64), "ax2"), nh.from_array(np.array([1], np.int64), "ax1")]
nodes = [
  h.make_node("Reshape", ["z", "shp"], ["z3"]),                     # 1 x k x 1
  h.make_node("Sub", ["z3", "edges"], ["d"]),                       # 1 x k x 7
  h.make_node("Mul", ["d", "gain"], ["dg"]),
  h.make_node("Clip", ["dg", "lo", "hi"], ["step"]),                # 0/1 per crossed edge
  h.make_node("Mul", ["step", "delta"], ["sd"]),
  h.make_node("ReduceSum", ["sd", "ax2"], ["inc"], keepdims=0),     # 1 x k
  h.make_node("Add", ["inc", "base"], ["contrib"]),                 # 1 x k explanation
  h.make_node("ReduceSum", ["contrib", "ax1"], ["s"], keepdims=1),
  h.make_node("Add", ["s", "bias"], ["logit"]),
  h.make_node("Sigmoid", ["logit"], ["prob"])]
g = h.make_graph(nodes, "gam_st", [h.make_tensor_value_info("z", T.FLOAT, [1, k])],
                 [h.make_tensor_value_info("prob", T.FLOAT, [1, 1]),
                  h.make_tensor_value_info("contrib", T.FLOAT, [1, k])], inits)
m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)]); m.ir_version = 8
onnx.checker.check_model(m); onnx.save(m, "gam_st.onnx")
# check against the lookup table on random inputs
z = np.random.default_rng(0).normal(size=(1000, k)).astype(np.float32)
s = ort.InferenceSession("gam_st.onnx")
err = max(np.abs(s.run(None, {"z": zi[None]})[1][0] - W[np.arange(k), (zi[:, None] > E).sum(1)]).max() for zi in z)
print("max |contrib - lookup| over 1000 inputs:", err)
