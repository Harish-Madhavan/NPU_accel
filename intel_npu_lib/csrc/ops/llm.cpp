#include "../include/ops.h"
#include "../include/ops_common.h"

#include <cmath>
#include <limits>
#include <openvino/opsets/opset1.hpp>
#include <openvino/opsets/opset3.hpp>
#include <openvino/opsets/opset4.hpp>
#include <openvino/opsets/opset5.hpp>
#include <openvino/opsets/opset8.hpp>
#include <openvino/opsets/opset13.hpp>

torch::Tensor npu_update_kv_cache(torch::Tensor cache, torch::Tensor new_kv,
                                  torch::Tensor position) {
    std::string key = get_key("update_kv_cache", {cache, new_kv, position});

    ov::element::Type ov_type = torch_dtype_to_ov(cache);
    ov::Shape cache_shape = get_ov_shape(cache);
    ov::Shape new_kv_shape = get_ov_shape(new_kv);
    ov::Shape pos_shape = get_ov_shape(position);

    auto arg_cache = std::make_shared<ov::opset1::Parameter>(ov_type, cache_shape);
    auto arg_new_kv = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(new_kv), new_kv_shape);
    auto arg_pos = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(position), pos_shape);

    int64_t seq_len = new_kv.size(1);

    std::shared_ptr<ov::Node> pos_node = arg_pos;
    if (position.scalar_type() != torch::kLong) {
        pos_node = std::make_shared<ov::opset1::Convert>(arg_pos, ov::element::i64);
    }

    // Stop position = position + seq_len
    auto seq_len_const = ov::opset1::Constant::create(ov::element::i64, {}, {seq_len});
    auto stop_node = std::make_shared<ov::opset1::Add>(pos_node, seq_len_const);

    auto step_const = ov::opset1::Constant::create(ov::element::i64, {}, {1});

    // Range: start, stop, step, output_type
    auto range_op =
        std::make_shared<ov::opset4::Range>(pos_node, stop_node, step_const, ov::element::i64);

    // ScatterUpdate: data, indices, updates, axis
    auto axis_const =
        ov::opset1::Constant::create(ov::element::i64, {}, {1});  // Axis 1 (sequence length dim)

    auto scatter_op =
        std::make_shared<ov::opset3::ScatterUpdate>(arg_cache, range_op, arg_new_kv, axis_const);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{scatter_op},
                                             ov::ParameterVector{arg_cache, arg_new_kv, arg_pos});

    return execute_op(key, model, {cache, new_kv, position});
}

torch::Tensor npu_rotary_embedding(torch::Tensor x, torch::Tensor cos, torch::Tensor sin) {
    x = x.contiguous();
    cos = cos.contiguous();
    sin = sin.contiguous();

    std::string key = get_key("rotary_embedding", {x, cos, sin});
    auto arg_x = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(x), get_ov_shape(x));
    auto arg_cos = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(cos), get_ov_shape(cos));
    auto arg_sin = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(sin), get_ov_shape(sin));

    int64_t last_dim = x.size(-1);
    int64_t half_dim = last_dim / 2;

    // Split x into x1 and x2 along last dimension
    auto split_lengths = ov::opset1::Constant::create(ov::element::i64, ov::Shape{2}, {half_dim, half_dim});
    auto axis_node = ov::opset1::Constant::create(ov::element::i64, ov::Shape{}, {-1});
    auto split = std::make_shared<ov::opset1::VariadicSplit>(arg_x, axis_node, split_lengths);

    auto x1 = split->output(0);
    auto x2 = split->output(1);

    // out1 = x1 * cos - x2 * sin
    auto x1_cos = std::make_shared<ov::opset1::Multiply>(x1, arg_cos);
    auto x2_sin = std::make_shared<ov::opset1::Multiply>(x2, arg_sin);
    auto out1 = std::make_shared<ov::opset1::Subtract>(x1_cos, x2_sin);

    // out2 = x1 * sin + x2 * cos
    auto x1_sin = std::make_shared<ov::opset1::Multiply>(x1, arg_sin);
    auto x2_cos = std::make_shared<ov::opset1::Multiply>(x2, arg_cos);
    auto out2 = std::make_shared<ov::opset1::Add>(x1_sin, x2_cos);

    // Concat along last axis
    auto concat = std::make_shared<ov::opset1::Concat>(ov::OutputVector{out1, out2}, -1);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{concat}, ov::ParameterVector{arg_x, arg_cos, arg_sin});
    return execute_op(key, model, {x, cos, sin});
}
