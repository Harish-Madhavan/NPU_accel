import logging
from collections import deque
from typing import Any

import numpy as np
import openvino as ov
import openvino.opset13 as ops

from intel_npu_acceleration.utils import clean_name as clean_node_name

logger = logging.getLogger(__name__)


def _build_placeholder_maps(
    all_placeholder_names: list[str],
) -> tuple[dict[str, int], dict[str, int]]:
    exact = {name.lower(): idx for idx, name in enumerate(all_placeholder_names)}
    cleaned = {clean_node_name(name): idx for idx, name in enumerate(all_placeholder_names)}
    return exact, cleaned


def freeze_inferred_reshape_dims(ov_model: ov.Model) -> int:
    """Replace `-1` dims in Reshape shape constants with concrete sizes.

    The NPU compiler requires static output bounds, but OpenVINO leaves `-1`
    (infer-dim) outputs dynamic — and that dynamism taints every downstream
    shape, failing compilation with "cannot compute output bounds". All
    shapes are static at this point in our pipeline (dynamic buckets re-trace
    per bucket), so every single `-1` is computable from its data input.

    Nodes are skipped (left dynamic) when the shape is not a Constant, the
    data shape is not static, there are multiple `-1`s, a `0` is present, or
    sizes are inconsistent. Iterates to let upstream freezes cascade.
    Returns the number of reshapes frozen.
    """
    frozen = 0
    for _ in range(3):
        changed = False
        for node in ov_model.get_ops():
            if node.get_type_name() != "Reshape":
                continue
            try:
                shape_src = node.input(1).get_source_output().get_node()
                if shape_src.get_type_name() != "Constant":
                    continue
                dims = [int(v) for v in np.asarray(shape_src.get_data()).reshape(-1)]
                if dims.count(-1) != 1 or any(d == 0 for d in dims):
                    continue
                data_shape = node.input(0).get_partial_shape()
                if not data_shape.is_static:
                    continue
                concrete = list(data_shape.get_shape())
                total = int(np.prod(concrete, dtype=np.int64))
                known = 1
                for d in dims:
                    if d != -1:
                        known *= d
                if known <= 0 or total % known != 0:
                    continue
                resolved = [total // known if d == -1 else d for d in dims]
                node.input(1).replace_source_output(
                    ops.constant(np.array(resolved, dtype=np.int64)).output(0)
                )
                frozen += 1
                changed = True
            except Exception as e:
                logger.debug(f"Reshape freeze skipped for {node.get_friendly_name()}: {e}")
        if not changed:
            break
    if frozen:
        logger.debug(f"Froze inferred dims in {frozen} Reshape nodes for NPU static bounds.")
    return frozen


def fold_scalar_parameter_inputs(
    ov_model: ov.Model,
    example_input_tuple: tuple,
    all_placeholder_names: list[str],
) -> ov.Model:
    """
    Replace scalar Parameter inputs with Constant nodes to enable compile-time
    folding of dynamic shapes, slices, and scalar control signals.
    """
    placeholder_name_to_idx, cleaned_placeholder_to_idx = _build_placeholder_maps(
        all_placeholder_names
    )

    parameters_to_keep = []
    for i, param in enumerate(ov_model.get_parameters()):
        name = param.get_friendly_name()
        name_lower = name.lower()

        idx = placeholder_name_to_idx.get(name_lower)
        if idx is None:
            idx = cleaned_placeholder_to_idx.get(clean_node_name(name), i)

        orig_val = (
            example_input_tuple[idx] if idx < len(example_input_tuple) else None
        )
        if isinstance(orig_val, bool):
            const_node = ops.constant(bool(orig_val), dtype=bool)
            param.output(0).replace(const_node.output(0))
            logger.debug(
                f"Replaced scalar bool input parameter '{name}' with Constant {orig_val}"
            )
        elif isinstance(orig_val, (int, float)):
            orig_type = param.get_element_type()
            if orig_type == ov.Type.boolean:
                const_node = ops.constant(bool(orig_val), dtype=bool)
            elif orig_type == ov.Type.i64:
                const_node = ops.constant(int(orig_val), dtype=np.int64)
            elif orig_type in [ov.Type.i32, ov.Type.i8, ov.Type.u8]:
                const_node = ops.constant(int(orig_val), dtype=np.int32)
            else:
                const_node = ops.constant(float(orig_val), dtype=np.float32)
            param.output(0).replace(const_node.output(0))
            logger.debug(
                f"Replaced scalar input parameter '{name}' with Constant {orig_val}"
            )
        else:
            parameters_to_keep.append(param)

    # Reconstruct Model with filtered parameter list
    results = [
        r.output(0) if hasattr(r, "output") else r for r in ov_model.get_results()
    ]
    return ov.Model(results, parameters_to_keep, ov_model.get_friendly_name())


def fold_lifted_parameter_inputs(
    ov_model: ov.Model,
    example_input_tuple: tuple,
    all_placeholder_names: list[str],
) -> tuple[ov.Model, list[int]]:
    """Fold lifted nn.Module parameters/buffers into OpenVINO Constant nodes.

    TorchDynamo lifts module weights and BatchNorm buffers into GraphModule
    placeholder inputs (``l_self_..._parameters_...`` / ``_buffers_...``).
    Converting them to OpenVINO Constants lets OpenVINO's ConstantFolding pass
    fuse BatchNorm into Conv2d and pre-pack weights for NPU at compile time.

    Returns ``(new_ov_model, folded_arg_indices)``.
    """
    import torch

    if torch.is_grad_enabled():
        return ov_model, []

    placeholder_name_to_idx, cleaned_placeholder_to_idx = _build_placeholder_maps(
        all_placeholder_names
    )

    parameters_to_keep = []
    folded_indices: list[int] = []
    for i, param in enumerate(ov_model.get_parameters()):
        name = param.get_friendly_name()
        name_lower = name.lower()
        idx = placeholder_name_to_idx.get(name_lower)
        if idx is None:
            idx = cleaned_placeholder_to_idx.get(clean_node_name(name), i)

        pname = all_placeholder_names[idx] if idx < len(all_placeholder_names) else name
        orig_val = example_input_tuple[idx] if idx < len(example_input_tuple) else None

        is_lifted_state = ("_parameters_" in pname or "_buffers_" in pname)
        if (
            is_lifted_state
            and isinstance(orig_val, torch.Tensor)
            and orig_val.device.type == "cpu"
        ):
            t = orig_val.detach().contiguous()
            if t.dtype == torch.bfloat16:
                t = t.to(torch.float16)
            np_val = t.numpy()
            target_ov_type = param.get_element_type()
            if target_ov_type == ov.Type.f16 and np_val.dtype != np.float16:
                np_val = np_val.astype(np.float16)
            elif target_ov_type == ov.Type.f32 and np_val.dtype != np.float32:
                np_val = np_val.astype(np.float32)
            const_node = ops.constant(np_val)
            param.output(0).replace(const_node.output(0))
            folded_indices.append(idx)
        else:
            parameters_to_keep.append(param)

    if not folded_indices:
        return ov_model, []

    results = [
        r.output(0) if hasattr(r, "output") else r for r in ov_model.get_results()
    ]
    logger.debug(
        f"Folded {len(folded_indices)} lifted module parameter/buffer inputs into OpenVINO Constants."
    )
    return ov.Model(results, parameters_to_keep, ov_model.get_friendly_name()), folded_indices


def reshape_model_inputs_to_static(
    ov_model: ov.Model,
    example_input_tuple: tuple,
    all_placeholder_names: list[str],
) -> None:
    """
    Reshape remaining non-scalar inputs to static shapes to satisfy NPU upper bound constraints.
    """
    new_shapes: dict[str, list[int]] = {}
    if len(ov_model.inputs) == len(example_input_tuple):
        # Exact 1-to-1 positional correspondence
        for i, inp in enumerate(ov_model.inputs):
            name = inp.any_name
            val = example_input_tuple[i]
            if hasattr(val, "shape"):
                new_shapes[name] = list(val.shape)
            else:
                new_shapes[name] = [1]
    else:
        placeholder_name_to_idx, cleaned_placeholder_to_idx = _build_placeholder_maps(
            all_placeholder_names
        )

        for i, inp in enumerate(ov_model.inputs):
            name = inp.any_name
            name_lower = name.lower()

            idx = placeholder_name_to_idx.get(name_lower)
            if idx is None:
                idx = cleaned_placeholder_to_idx.get(clean_node_name(name))

            if idx is not None and idx < len(example_input_tuple):
                val = example_input_tuple[idx]
                if hasattr(val, "shape"):
                    new_shapes[name] = list(val.shape)
                else:
                    new_shapes[name] = [1]
            elif i < len(example_input_tuple) and hasattr(example_input_tuple[i], "shape"):
                new_shapes[name] = list(example_input_tuple[i].shape)
            else:
                p_shape = inp.get_partial_shape()
                sh = []
                for dim in p_shape:
                    if dim.is_dynamic:
                        sh.append(1)
                    else:
                        sh.append(dim.get_length())
                new_shapes[name] = sh
    ov_model.reshape(new_shapes)


def transform_stateful_kv_cache(
    ov_model: ov.Model,
    stateful: bool,
    stateful_modules: list[Any],
) -> ov.Model:
    """
    Transform functional KV cache Scatter operations into stateful ReadValue / Assign
    variable sinks mapped directly to NPU internal memory registers.
    """
    if not stateful and len(stateful_modules) == 0:
        return ov_model

    range_nodes = []
    scatter_nodes = []
    for op in ov_model.get_ordered_ops():
        if op.get_type_name() == "Range":
            range_nodes.append(op)
        elif "Scatter" in op.get_type_name():
            scatter_nodes.append(op)

    if len(scatter_nodes) == 0:
        return ov_model

    sinks = []
    variables = []
    replaced_param_names = set()

    for idx in range(len(scatter_nodes)):
        first_input_node = scatter_nodes[idx].input_value(0).get_node()
        if first_input_node.get_type_name() == "Parameter":
            replaced_param_names.add(first_input_node.get_friendly_name())

        p_shape = scatter_nodes[idx].input_value(0).get_partial_shape()
        cache_shape = []
        for dim in p_shape:
            if dim.is_dynamic:
                cache_shape.append(1)
            else:
                cache_shape.append(dim.get_length())

        pos_shape = [1]

        # Cache variable (preserve input cache element type when static)
        cache_elem_type = scatter_nodes[idx].input_value(0).get_element_type()
        if cache_elem_type == ov.Type.dynamic:
            cache_elem_type = ov.Type.f32
        info_cache = ov.op.util.VariableInfo()
        info_cache.data_shape = ov.PartialShape(cache_shape)
        info_cache.data_type = cache_elem_type
        info_cache.variable_id = f"auto_cache_functional_{idx}_cache_state"
        var_cache = ov.op.util.Variable(info_cache)
        variables.append(var_cache)

        # Force position variable to f32 to satisfy NPU hardware constraints
        info_pos = ov.op.util.VariableInfo()
        info_pos.data_shape = ov.PartialShape(pos_shape)
        info_pos.data_type = ov.Type.f32
        info_pos.variable_id = f"auto_cache_functional_{idx}_pos_state"
        var_pos = ov.op.util.Variable(info_pos)
        variables.append(var_pos)

        read_cache = ops.read_value(var_cache)
        read_pos = ops.read_value(var_pos)

        updates_val = scatter_nodes[idx].input_value(2)
        new_kv_shape = ops.shape_of(updates_val)
        seq_len = ops.gather(
            new_kv_shape,
            ops.constant([1], dtype=np.int32),
            ops.constant([0], dtype=np.int32),
        )
        seq_len = ops.squeeze(seq_len, ops.constant([0], dtype=np.int32))

        seq_len_f32 = ops.convert(seq_len, destination_type=ov.Type.f32)
        seq_len_1d = ops.reshape(
            seq_len_f32, ops.constant([1], dtype=np.int64), special_zero=False
        )

        new_pos = ops.add(read_pos, seq_len_1d)

        # Convert read_pos to i32 and build [pos, pos+1, ..., pos+seq_len-1] indices for ScatterUpdate
        pos_i32 = ops.convert(read_pos, destination_type=ov.Type.i32)
        updates_shape = updates_val.get_partial_shape()
        static_seq_len = (
            updates_shape[1].get_length()
            if updates_shape.rank.is_static and updates_shape.rank.get_length() > 1 and updates_shape[1].is_static
            else None
        )
        if static_seq_len == 1:
            scatter_indices = pos_i32
        else:
            start_scalar = ops.squeeze(pos_i32, ops.constant([0], dtype=np.int32))
            seq_len_i32 = ops.convert(seq_len, destination_type=ov.Type.i32)
            stop_scalar = ops.add(start_scalar, seq_len_i32)
            scatter_indices = ops.range(
                start_scalar,
                stop_scalar,
                ops.constant(1, dtype=np.int32),
                output_type=ov.Type.i32,
            )

        # Standard ScatterUpdate: axis = 1
        axis_const = ops.constant([1], dtype=np.int32)
        updated_cache = ops.scatter_update(
            read_cache, scatter_indices, updates_val, axis_const
        )

        # Replace all usages of the original ScatterElementsUpdate node with ScatterUpdate node
        scatter_nodes[idx].output(0).replace(updated_cache.output(0))

        # Assign sinks
        assign_cache = ops.assign(updated_cache, var_cache)
        sinks.append(assign_cache)

        assign_pos = ops.assign(new_pos, var_pos)
        sinks.append(assign_pos)

    # Reconstruct final stateful Model with only active remaining Parameters
    remaining_params = [
        p
        for p in ov_model.get_parameters()
        if p.get_friendly_name() not in replaced_param_names
    ]
    results_outputs = [
        r.output(0) if hasattr(r, "output") else r for r in ov_model.get_results()
    ]

    # Perform reachability analysis from outputs and sinks to clean up unused parameters
    reachable_nodes: set[Any] = set()
    queue: deque = deque()
    for r in results_outputs:
        node = r.get_node() if hasattr(r, "get_node") else r
        if node not in reachable_nodes:
            reachable_nodes.add(node)
            queue.append(node)
    for s in sinks:
        node = s.get_node() if hasattr(s, "get_node") else s
        if node not in reachable_nodes:
            reachable_nodes.add(node)
            queue.append(node)

    while queue:
        curr = queue.popleft()
        for inp in curr.inputs():
            src_node = inp.get_source_output().get_node()
            if src_node not in reachable_nodes:
                reachable_nodes.add(src_node)
                queue.append(src_node)

    remaining_params = [p for p in remaining_params if p in reachable_nodes]

    return ov.Model(
        results_outputs,
        sinks,
        remaining_params,
        variables,
        "Stateful_NPU_Model",
    )


def transform_quantized_weights(
    ov_model: ov.Model,
    model: Any,
) -> ov.Model:
    """Transform dequantized Linear weights into native OpenVINO INT8/INT4 QDQ nodes.

    Must run after `optimize_ov_model()` (specifically after `ConstantFolding`) so
    OpenVINO does not fold the QDQ subgraphs back into dense FP16/FP32 Constants.
    Matches the existing Constant element type (`f16` or `f32`) so downstream
    MatMul nodes remain type-consistent.

    Supported quantization metadata on `torch.nn.Linear`:
      - `int8`: Constant(i8) -> Convert(target_t) -> Multiply(scale)
      - `int4`: Constant(u4) -> Convert(target_t) -> Subtract(zp) -> Multiply(scale)
      - `int4_sym`: Constant(i4) -> Convert(target_t) -> Multiply(scale)
    """
    import torch
    import torch.nn as nn

    from intel_npu_acceleration._functional.utils import unpack_int4_packed

    if not isinstance(model, nn.Module):
        return ov_model

    quantized_linears: dict[str, nn.Linear] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            qm = getattr(module, "quantization_mode", None)
            if qm in ("int8", "int4", "int4_sym") and hasattr(module, "weight_scale"):
                quantized_linears[f"{name}.weight"] = module

    if not quantized_linears:
        return ov_model

    # Pre-index keys by trailing dotted segments to avoid O(ops * linears) suffix scans.
    suffix_index: dict[str, list[str]] = {}
    for key in quantized_linears:
        parts = key.split(".")
        for start in range(1, len(parts)):
            suffix = ".".join(parts[start:])
            suffix_index.setdefault(suffix, []).append(key)

    replaced_count = 0
    for op in list(ov_model.get_ops()):
        if op.get_type_name() != "Constant":
            continue

        fname = op.get_friendly_name()
        # Normalize friendly name prefixes produced by TorchDynamo / OpenVINO
        pname = fname
        for prefix in ("self.", "__module."):
            if pname.startswith(prefix):
                pname = pname[len(prefix) :]

        if pname not in quantized_linears:
            parts = pname.split(".")
            matched_key: str | None = None
            for start in range(1, len(parts)):
                candidates = suffix_index.get(".".join(parts[start:]))
                if candidates and len(candidates) == 1:
                    matched_key = candidates[0]
                    break
            if matched_key is None:
                continue
            pname = matched_key

        lmod = quantized_linears[pname]
        target_ov_type = op.get_output_element_type(0)
        np_dtype = np.float16 if target_ov_type == ov.Type.f16 else np.float32
        ws = lmod.weight_scale
        if isinstance(ws, torch.Tensor):
            scale = ws.detach().cpu().numpy().astype(np_dtype)
        else:
            scale = np.array(ws, dtype=np_dtype)

        is_per_group = (
            getattr(lmod, "quantization_granularity", None) == "per-group"
            and scale.ndim == 3
        )
        if lmod.quantization_mode in ("int8", "int4_sym"):
            ov_q_type = ov.Type.i8 if lmod.quantization_mode == "int8" else ov.Type.i4
            w_q = lmod.weight.data.detach().cpu().numpy()
            c_q = ops.constant(w_q, dtype=ov_q_type, name=fname + "/quant")
            c_f = ops.convert(c_q, destination_type=target_ov_type)
            s_const = ops.constant(scale, dtype=target_ov_type, name=fname + "/scale")
            if is_per_group:
                out_f, in_f = w_q.shape
                g_size = getattr(lmod, "weight_group_size", in_f // scale.shape[1])
                c_f_g = ops.reshape(c_f, ops.constant([out_f, scale.shape[1], g_size], dtype=np.int64), special_zero=False)
                qdq_g = ops.multiply(c_f_g, s_const, name=fname + "/dequant_grp")
                qdq = ops.reshape(qdq_g, ops.constant([out_f, in_f], dtype=np.int64), special_zero=False, name=fname + "/dequant")
            else:
                qdq = ops.multiply(c_f, s_const, name=fname + "/dequant")
            op.output(0).replace(qdq.output(0))
            replaced_count += 1
        elif lmod.quantization_mode == "int4":
            w_u8 = lmod.weight.data.detach().cpu()
            w_unp = unpack_int4_packed(w_u8).numpy().astype(np.uint8)
            zp = getattr(lmod, "weight_zero_point", None)
            c_u4 = ops.constant(w_unp, dtype=ov.Type.u4, name=fname + "/int4")
            c_f = ops.convert(c_u4, destination_type=target_ov_type)
            s_const = ops.constant(scale, dtype=target_ov_type, name=fname + "/scale")
            if is_per_group:
                out_f, in_f = w_unp.shape
                g_size = getattr(lmod, "weight_group_size", in_f // scale.shape[1])
                c_f = ops.reshape(c_f, ops.constant([out_f, scale.shape[1], g_size], dtype=np.int64), special_zero=False)
            if zp is not None:
                zp_np = (
                    zp.detach().cpu().numpy().astype(np_dtype)
                    if isinstance(zp, torch.Tensor)
                    else np_dtype(zp)
                )
                zp_const = ops.constant(zp_np, dtype=target_ov_type, name=fname + "/zp")
                sub_zp = ops.subtract(c_f, zp_const, name=fname + "/sub_zp")
                qdq = ops.multiply(sub_zp, s_const, name=fname + "/dequant")
            else:
                qdq = ops.multiply(c_f, s_const, name=fname + "/dequant")
            if is_per_group:
                qdq = ops.reshape(qdq, ops.constant([out_f, in_f], dtype=np.int64), special_zero=False, name=fname + "/dequant_flat")
            op.output(0).replace(qdq.output(0))
            replaced_count += 1

    if replaced_count > 0:
        ov_model.validate_nodes_and_infer_types()
        logger.info(
            f"Successfully converted {replaced_count} quantized weights into native OpenVINO QDQ hardware nodes."
        )
    return ov_model


def configure_input_ppp(inp_info: Any, cfg: dict[str, Any]) -> None:
    """Configure input pre-processing steps using OpenVINO PrePostProcessor."""
    if "shape" in cfg:
        inp_info.tensor().set_shape(list(cfg["shape"]))
    if "layout" in cfg:
        inp_info.tensor().set_layout(ov.Layout(cfg["layout"]))

    if "element_type" in cfg:
        t = cfg["element_type"]
        if isinstance(t, str):
            t = getattr(ov.Type, t) if hasattr(ov.Type, t) else ov.Type.u8
        inp_info.tensor().set_element_type(t)

    if "model_layout" in cfg:
        inp_info.model().set_layout(ov.Layout(cfg["model_layout"]))

    if "color_format" in cfg:
        from openvino.preprocess import ColorFormat

        cf_name = cfg["color_format"]
        cf = (
            getattr(ColorFormat, cf_name)
            if hasattr(ColorFormat, cf_name)
            else ColorFormat.BGR
        )
        inp_info.tensor().set_color_format(cf)

    if "model_color_format" in cfg:
        from openvino.preprocess import ColorFormat

        cf_name = cfg["model_color_format"]
        cf = (
            getattr(ColorFormat, cf_name)
            if hasattr(ColorFormat, cf_name)
            else ColorFormat.RGB
        )
        inp_info.preprocess().convert_color(cf)

    if "mean" in cfg or "scale" in cfg or "resize" in cfg:
        preprocess_steps = inp_info.preprocess()

        t_cfg = cfg.get("element_type", ov.Type.u8)
        if isinstance(t_cfg, str):
            t_cfg = getattr(ov.Type, t_cfg) if hasattr(ov.Type, t_cfg) else ov.Type.u8
        if t_cfg in [
            ov.Type.u8,
            ov.Type.i8,
            ov.Type.u16,
            ov.Type.i16,
            ov.Type.i32,
            ov.Type.i64,
        ]:
            preprocess_steps.convert_element_type(ov.Type.f32)

        if "resize" in cfg:
            from openvino.preprocess import ResizeAlgorithm

            h_target, w_target = cfg["resize"]
            preprocess_steps.resize(ResizeAlgorithm.RESIZE_LINEAR, h_target, w_target)

        if "mean" in cfg:
            preprocess_steps.mean(cfg["mean"])
        if "scale" in cfg:
            preprocess_steps.scale(cfg["scale"])

    if "layout" in cfg and "model_layout" in cfg:
        inp_info.preprocess().convert_layout(ov.Layout(cfg["model_layout"]))


def configure_output_ppp(out_info: Any, cfg: dict[str, Any]) -> None:
    """Configure output post-processing steps using OpenVINO PrePostProcessor."""
    if "element_type" in cfg:
        t = cfg["element_type"]
        if isinstance(t, str):
            t = getattr(ov.Type, t) if hasattr(ov.Type, t) else ov.Type.f32
        out_info.tensor().set_element_type(t)


def apply_pre_post_processing(
    ov_model: ov.Model, preprocess_config: dict[str, Any] | None
) -> ov.Model:
    """
    Apply OpenVINO PrePostProcessor (PPP) pipeline to offload layout transpositions,
    precision casting, and normalizations directly into the compiled NPU graph.
    """
    if not preprocess_config:
        return ov_model

    from openvino.preprocess import PrePostProcessor

    ppp = PrePostProcessor(ov_model)

    if "input" in preprocess_config:
        inp_cfg = preprocess_config["input"]
        _single_input_keys = {
            "layout",
            "element_type",
            "model_layout",
            "mean",
            "scale",
            "shape",
            "color_format",
            "model_color_format",
            "resize",
        }
        if isinstance(inp_cfg, dict) and not any(k in _single_input_keys for k in inp_cfg):
            for idx, item_cfg in inp_cfg.items():
                configure_input_ppp(ppp.input(idx), item_cfg)
        else:
            configure_input_ppp(ppp.input(0), inp_cfg)

    if "output" in preprocess_config:
        out_cfg = preprocess_config["output"]
        if isinstance(out_cfg, dict) and not any(
            k in ["element_type"] for k in out_cfg
        ):
            for idx, item_cfg in out_cfg.items():
                configure_output_ppp(ppp.output(idx), item_cfg)
        else:
            configure_output_ppp(ppp.output(0), out_cfg)

    return ppp.build()


def optimize_ov_model(ov_model: ov.Model, precision: str = "auto") -> ov.Model:
    """
    Run built-in OpenVINO transformation passes (ConstantFolding, Validate, ConvertFP32ToFP16)
    to optimize the computational graph before compiling to NPU hardware.
    """
    try:
        import openvino.passes as ov_passes

        manager = ov_passes.Manager()
        if precision.lower() in ["fp16", "f16"]:
            if hasattr(ov_passes, "ConvertFP32ToFP16"):
                manager.register_pass(ov_passes.ConvertFP32ToFP16())
                logger.debug("Registered OpenVINO ConvertFP32ToFP16 precision transformation pass.")

        if hasattr(ov_passes, "ConstantFolding"):
            manager.register_pass(ov_passes.ConstantFolding())
        if hasattr(ov_passes, "Validate"):
            manager.register_pass(ov_passes.Validate())

        manager.run_passes(ov_model)
        logger.debug("Successfully executed OpenVINO Pass Manager.")
    except Exception as e:
        logger.debug(f"OpenVINO Pass Manager skipped: {e}")
    return ov_model


def serialize_openvino_model(
    ov_model: ov.Model, xml_path: str, bin_path: str | None = None
) -> None:
    """
    Serialize an OpenVINO Model into Intermediate Representation (.xml and .bin).
    """
    if bin_path:
        ov.serialize(ov_model, xml_path, bin_path)
    else:
        ov.serialize(ov_model, xml_path)

