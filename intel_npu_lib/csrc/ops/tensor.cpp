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

torch::Tensor npu_transpose(torch::Tensor input, std::vector<int64_t> permutation) {
    std::string key = get_key("transpose", {input}, format_int_list("transpose_", permutation));
    auto arg_input =
        std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(input), get_ov_shape(input));
    auto perm_const =
        ov::opset1::Constant::create(ov::element::i64, ov::Shape{permutation.size()}, permutation);
    auto op = std::make_shared<ov::opset1::Transpose>(arg_input, perm_const);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{arg_input});
    return execute_op(key, model, {input});
}

torch::Tensor npu_reshape(torch::Tensor input, std::vector<int64_t> shape) {
    std::string key = get_key("reshape", {input}, format_int_list("reshape_", shape));
    auto arg_input =
        std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(input), get_ov_shape(input));
    auto shape_const =
        ov::opset1::Constant::create(ov::element::i64, ov::Shape{shape.size()}, shape);
    auto op = std::make_shared<ov::opset1::Reshape>(arg_input, shape_const, false);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{arg_input});
    return execute_op(key, model, {input});
}

torch::Tensor npu_squeeze(torch::Tensor input, std::vector<int64_t> dims) {
    std::string key = get_key("squeeze", {input}, format_int_list("squeeze_", dims));
    auto arg_input =
        std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(input), get_ov_shape(input));

    std::shared_ptr<ov::Node> op;
    if (dims.empty()) {
        op = std::make_shared<ov::opset1::Squeeze>(arg_input);
    } else {
        auto axes_const =
            ov::opset1::Constant::create(ov::element::i64, ov::Shape{dims.size()}, dims);
        op = std::make_shared<ov::opset1::Squeeze>(arg_input, axes_const);
    }

    auto model = std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{arg_input});
    return execute_op(key, model, {input});
}

torch::Tensor npu_unsqueeze(torch::Tensor input, std::vector<int64_t> dims) {
    std::string key = get_key("unsqueeze", {input}, format_int_list("unsqueeze_", dims));
    auto arg_input =
        std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(input), get_ov_shape(input));
    auto axes_const = ov::opset1::Constant::create(ov::element::i64, ov::Shape{dims.size()}, dims);
    auto op = std::make_shared<ov::opset1::Unsqueeze>(arg_input, axes_const);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{arg_input});
    return execute_op(key, model, {input});
}

torch::Tensor npu_cat(std::vector<torch::Tensor> tensors, int64_t dim) {
    if (tensors.empty()) throw std::runtime_error("npu_cat expects at least one tensor");
    if (dim < 0) dim += tensors[0].dim();
    std::string key = get_key("cat", tensors, std::to_string(dim));

    ov::ParameterVector params;
    ov::OutputVector concat_inputs;

    for (const auto& t : tensors) {
        auto param = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(t), get_ov_shape(t));
        params.push_back(param);
        concat_inputs.push_back(param);
    }

    auto concat = std::make_shared<ov::opset1::Concat>(concat_inputs, dim);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{concat}, params);
    return execute_op(key, model, tensors);
}

torch::Tensor npu_stack(std::vector<torch::Tensor> tensors, int64_t dim) {
    if (tensors.empty()) throw std::runtime_error("npu_stack expects at least one tensor");
    int64_t rank = tensors[0].dim();
    if (dim < 0) dim += rank + 1;

    std::string key = get_key("stack", tensors, std::to_string(dim));

    ov::ParameterVector params;
    ov::OutputVector concat_inputs;

    for (const auto& t : tensors) {
        auto param = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(t), get_ov_shape(t));
        params.push_back(param);

        auto unsqueeze_dim = ov::opset1::Constant::create(ov::element::i64, {1}, {dim});
        auto unsqueeze = std::make_shared<ov::opset1::Unsqueeze>(param, unsqueeze_dim);
        concat_inputs.push_back(unsqueeze);
    }

    auto concat = std::make_shared<ov::opset1::Concat>(concat_inputs, dim);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{concat}, params);
    return execute_op(key, model, tensors);
}

torch::Tensor npu_mean(torch::Tensor input, std::vector<int64_t> dim, bool keepdim) {
    std::string extra;
    extra.reserve(32);
    for (auto d : dim) {
        extra += std::to_string(d);
        extra += ",";
    }
    extra += keepdim ? "1" : "0";
    std::string key = get_key("mean", {input}, extra);

    auto arg_input =
        std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(input), get_ov_shape(input));

    if (dim.empty()) {
        int64_t rank = input.dim();
        for (int64_t i = 0; i < rank; ++i) dim.push_back(i);
    }

    auto axes = ov::opset1::Constant::create(ov::element::i64, {dim.size()}, dim);
    auto reduce = std::make_shared<ov::opset1::ReduceMean>(arg_input, axes, keepdim);

    auto model =
        std::make_shared<ov::Model>(ov::OutputVector{reduce}, ov::ParameterVector{arg_input});
    return execute_op(key, model, {input});
}

torch::Tensor npu_index_select(torch::Tensor input, int64_t dim, torch::Tensor index) {
    std::string key = get_key("index_select", {input, index}, std::to_string(dim));
    auto arg_input =
        std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(input), get_ov_shape(input));
    auto arg_index =
        std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(index), get_ov_shape(index));
    auto axis_const = ov::opset1::Constant::create(ov::element::i64, ov::Shape{}, {dim});
    auto op = std::make_shared<ov::opset1::Gather>(arg_input, arg_index, axis_const);
    auto model =
        std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{arg_input, arg_index});
    return execute_op(key, model, {input, index});
}

torch::Tensor npu_embedding(torch::Tensor weight, torch::Tensor indices) {
    std::string key = get_key("embedding", {weight, indices});
    auto arg_w = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(weight), get_ov_shape(weight));
    auto arg_idx = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(indices), get_ov_shape(indices));
    auto axis = ov::opset1::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gather = std::make_shared<ov::opset8::Gather>(arg_w, arg_idx, axis);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{gather}, ov::ParameterVector{arg_w, arg_idx});
    return execute_op(key, model, {weight, indices});
}

torch::Tensor npu_embedding_backward(torch::Tensor grad_output, torch::Tensor indices, int64_t num_embeddings) {
    // Embedding gradient as a Level Zero graph: one-hot expand indices, then
    // grad_weight = one_hot(indices)^T @ grad_output. Additive accumulation
    // over duplicate indices falls out of the matrix product, matching
    // aten::embedding_backward (dense, no padding_idx scaling).
    int64_t E = grad_output.size(-1);
    int64_t S = indices.numel();
    auto go_flat = grad_output.reshape({S, E}).contiguous();
    auto idx_flat = indices.reshape({-1}).contiguous();

    std::string key = get_key("embedding_backward", {go_flat, idx_flat}, std::to_string(num_embeddings));
    ov::element::Type go_type = torch_dtype_to_ov(go_flat);
    auto arg_go = std::make_shared<ov::opset1::Parameter>(go_type, get_ov_shape(go_flat));
    auto arg_idx = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(idx_flat), get_ov_shape(idx_flat));

    auto depth = i64_scalar(num_embeddings);
    auto on = ov::opset1::Constant::create(go_type, ov::Shape{}, {1.0f});
    auto off = ov::opset1::Constant::create(go_type, ov::Shape{}, {0.0f});
    auto oh = std::make_shared<ov::opset1::OneHot>(arg_idx, depth, on, off, -1);
    auto perm = ov::opset1::Constant::create(ov::element::i64, ov::Shape{2}, {1, 0});
    auto oh_t = std::make_shared<ov::opset1::Transpose>(oh, perm);
    auto grad_w = std::make_shared<ov::opset1::MatMul>(oh_t, arg_go, false, false);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{grad_w}, ov::ParameterVector{arg_go, arg_idx});
    return execute_op(key, model, {go_flat, idx_flat});
}
