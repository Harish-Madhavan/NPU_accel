#pragma once

#include <torch/extension.h>
#include <openvino/openvino.hpp>
#include <openvino/opsets/opset1.hpp>
#include <string>
#include <vector>

#include "device.h"

/**
 * @file ops_common.h
 * @brief Shared OpenVINO graph-building, dtype/shape, and execution helpers for NPU ops.
 */

ov::element::Type torch_dtype_to_ov(const torch::Tensor& t);
torch::Dtype ov_dtype_to_torch(ov::element::Type ov_type);
torch::Tensor ensure_contiguous(const torch::Tensor& t);
ov::Shape get_ov_shape(const torch::Tensor& t);
std::string format_int_list(const std::string& prefix, const std::vector<int64_t>& vec);
std::string format_double(double v);
std::string get_shape_str(const torch::Tensor& t);
std::string get_key(const std::string& op_name, const std::vector<torch::Tensor>& inputs,
                    const std::string& extra_args = "");

std::shared_ptr<ov::Node> i64_const(const std::vector<int64_t>& vals);
std::shared_ptr<ov::Node> i64_scalar(int64_t v);
torch::Tensor mul_scalar(const torch::Tensor& t, double value);

std::vector<torch::Tensor> execute_multi_output_op_with_full_key(
    const std::string& key,
    const std::string& full_key,
    std::shared_ptr<ov::Model> model,
    const std::vector<torch::Tensor>& inputs);

std::vector<torch::Tensor> execute_multi_output_op(const std::string& key,
                                                   std::shared_ptr<ov::Model> model,
                                                   const std::vector<torch::Tensor>& inputs);

torch::Tensor execute_op(const std::string& key, std::shared_ptr<ov::Model> model,
                         const std::vector<torch::Tensor>& inputs);

template <typename BuilderFn>
std::vector<torch::Tensor> execute_multi_output_op_lazy(const std::string& key,
                                                        BuilderFn&& build_model,
                                                        const std::vector<torch::Tensor>& inputs) {
    auto& backend = NPUBackend::getInstance();
    const std::string full_key = key + "_" + backend.getCompileConfigKey();
    std::shared_ptr<ov::Model> model = backend.hasCachedModel(full_key) ? nullptr : build_model();
    return execute_multi_output_op_with_full_key(key, full_key, std::move(model), inputs);
}

template <typename BuilderFn>
torch::Tensor execute_op_lazy(const std::string& key, BuilderFn&& build_model,
                              const std::vector<torch::Tensor>& inputs) {
    auto results = execute_multi_output_op_lazy(key, std::forward<BuilderFn>(build_model), inputs);
    TORCH_CHECK(!results.empty(), "[Intel NPU] Execution produced no outputs for key '", key, "'");
    return std::move(results[0]);
}

template <typename OpT>
torch::Tensor execute_unary_op_helper(const std::string& name, torch::Tensor a) {
    std::string key = get_key(name, {a});
    return execute_op_lazy(
        key,
        [&]() {
            auto arg_a = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(a), get_ov_shape(a));
            auto op = std::make_shared<OpT>(arg_a);
            return std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{arg_a});
        },
        {a});
}

template <typename OpT>
torch::Tensor execute_binary_op_helper(const std::string& name, torch::Tensor a, torch::Tensor b) {
    std::string key = get_key(name, {a, b});
    return execute_op_lazy(
        key,
        [&]() {
            ov::element::Type type_a = torch_dtype_to_ov(a);
            ov::element::Type type_b = torch_dtype_to_ov(b);

            ov::element::Type fp_type = ov::element::f32;
            if (type_a == ov::element::f64 || type_b == ov::element::f64) {
                fp_type = ov::element::f64;
            } else if (type_a == ov::element::f16 && type_b == ov::element::f16) {
                fp_type = ov::element::f16;
            }

            auto arg_a = std::make_shared<ov::opset1::Parameter>(type_a, get_ov_shape(a));
            auto arg_b = std::make_shared<ov::opset1::Parameter>(type_b, get_ov_shape(b));

            std::shared_ptr<ov::Node> node_a = arg_a;
            std::shared_ptr<ov::Node> node_b = arg_b;

            if (type_a != fp_type) node_a = std::make_shared<ov::opset1::Convert>(arg_a, fp_type);
            if (type_b != fp_type) node_b = std::make_shared<ov::opset1::Convert>(arg_b, fp_type);

            auto op = std::make_shared<OpT>(node_a, node_b);
            return std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{arg_a, arg_b});
        },
        {a, b});
}
