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

torch::Tensor npu_add(torch::Tensor a, torch::Tensor b) {
    return execute_binary_op_helper<ov::opset1::Add>("add", a, b);
}

torch::Tensor npu_sub(torch::Tensor a, torch::Tensor b) {
    return execute_binary_op_helper<ov::opset1::Subtract>("sub", a, b);
}

torch::Tensor npu_neg(torch::Tensor a) {
    return execute_unary_op_helper<ov::opset1::Negative>("neg", a);
}

torch::Tensor npu_mul(torch::Tensor a, torch::Tensor b) {
    return execute_binary_op_helper<ov::opset1::Multiply>("mul", a, b);
}

torch::Tensor npu_div(torch::Tensor a, torch::Tensor b) {
    return execute_binary_op_helper<ov::opset1::Divide>("div", a, b);
}

torch::Tensor npu_sin(torch::Tensor a) {
    return execute_unary_op_helper<ov::opset1::Sin>("sin", a);
}

torch::Tensor npu_cos(torch::Tensor a) {
    return execute_unary_op_helper<ov::opset1::Cos>("cos", a);
}

torch::Tensor npu_exp(torch::Tensor a) {
    return execute_unary_op_helper<ov::opset1::Exp>("exp", a);
}

torch::Tensor npu_sqrt(torch::Tensor a) {
    return execute_unary_op_helper<ov::opset1::Sqrt>("sqrt", a);
}

torch::Tensor npu_abs(torch::Tensor a) {
    return execute_unary_op_helper<ov::opset1::Abs>("abs", a);
}

torch::Tensor npu_sign(torch::Tensor a) {
    return execute_unary_op_helper<ov::opset1::Sign>("sign", a);
}

torch::Tensor npu_rsqrt(torch::Tensor a) {
    // No dedicated Rsqrt op: x^(-0.5) via Power with a constant exponent.
    std::string key = get_key("rsqrt", {a});
    auto arg_a = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(a), get_ov_shape(a));
    auto exp = ov::opset1::Constant::create(torch_dtype_to_ov(a), ov::Shape{}, {-0.5f});
    auto op = std::make_shared<ov::opset1::Power>(arg_a, exp);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{arg_a});
    return execute_op(key, model, {a});
}

torch::Tensor npu_pow(torch::Tensor a, torch::Tensor exponent) {
    return execute_binary_op_helper<ov::opset1::Power>("pow", a, exponent);
}

torch::Tensor npu_clamp(torch::Tensor a, double min_val, double max_val) {
    std::string key =
        get_key("clamp", {a}, format_double(min_val) + "_" + format_double(max_val));
    auto arg_a = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(a), get_ov_shape(a));
    auto op = std::make_shared<ov::opset1::Clamp>(arg_a, min_val, max_val);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{arg_a});
    return execute_op(key, model, {a});
}

torch::Tensor npu_where(torch::Tensor condition, torch::Tensor a, torch::Tensor b) {
    std::string key = get_key("where", {condition, a, b});
    auto arg_c =
        std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(condition), get_ov_shape(condition));
    auto arg_a = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(a), get_ov_shape(a));
    auto arg_b = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(b), get_ov_shape(b));
    auto op = std::make_shared<ov::opset1::Select>(arg_c, arg_a, arg_b);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{op},
                                             ov::ParameterVector{arg_c, arg_a, arg_b});
    return execute_op(key, model, {condition, a, b});
}

torch::Tensor npu_triu(torch::Tensor a, int64_t diagonal) {
    // Triangular mask is shape-static CPU metadata; the multiply runs on NPU.
    auto mask = torch::triu(torch::ones(a.sizes(), a.options()), diagonal);
    return npu_mul(a, mask);
}

torch::Tensor npu_sin_backward(torch::Tensor grad_output, torch::Tensor input) {
    return npu_mul(grad_output, npu_cos(input));
}

torch::Tensor npu_cos_backward(torch::Tensor grad_output, torch::Tensor input) {
    return npu_mul(grad_output, npu_neg(npu_sin(input)));
}

torch::Tensor npu_exp_backward(torch::Tensor grad_output, torch::Tensor input) {
    return npu_mul(grad_output, npu_exp(input));
}

torch::Tensor npu_sqrt_backward(torch::Tensor grad_output, torch::Tensor input) {
    // d/dx sqrt(x) = 0.5 / sqrt(x)
    return mul_scalar(npu_mul(grad_output, npu_rsqrt(input)), 0.5);
}

torch::Tensor npu_abs_backward(torch::Tensor grad_output, torch::Tensor input) {
    return npu_mul(grad_output, npu_sign(input));
}

torch::Tensor npu_rsqrt_backward(torch::Tensor grad_output, torch::Tensor input) {
    // d/dx x^(-0.5) = -0.5 * x^(-1.5)
    auto exp = torch::full({}, -1.5, input.options());
    return mul_scalar(npu_mul(grad_output, npu_pow(input, exp)), -0.5);
}

torch::Tensor npu_pow_backward(torch::Tensor grad_output, torch::Tensor a, torch::Tensor exponent) {
    // grad_a = go * b * a^(b-1). Exponent gradients route to the CPU fallback.
    auto one = torch::ones({}, a.options());
    auto dec = npu_sub(exponent, one);
    return npu_mul(grad_output, npu_mul(exponent, npu_pow(a, dec)));
}

torch::Tensor npu_clamp_backward(torch::Tensor grad_output, torch::Tensor input, double min_val,
                                 double max_val) {
    std::string key = get_key("clamp_backward", {grad_output, input},
                              format_double(min_val) + "_" + format_double(max_val));
    auto arg_g =
        std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad_output), get_ov_shape(grad_output));
    auto arg_x =
        std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(input), get_ov_shape(input));
    auto elem_type = arg_x->get_element_type();
    auto lo = ov::opset1::Constant::create(elem_type, ov::Shape{}, {(float)min_val});
    auto hi = ov::opset1::Constant::create(elem_type, ov::Shape{}, {(float)max_val});
    auto ge = std::make_shared<ov::opset1::GreaterEqual>(arg_x, lo);
    auto le = std::make_shared<ov::opset1::LessEqual>(arg_x, hi);
    auto both = std::make_shared<ov::opset1::LogicalAnd>(ge, le);
    auto mask = std::make_shared<ov::opset1::Convert>(both, elem_type);
    auto grad = std::make_shared<ov::opset1::Multiply>(arg_g, mask);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{grad},
                                             ov::ParameterVector{arg_g, arg_x});
    return execute_op(key, model, {grad_output, input});
}

std::vector<torch::Tensor> npu_where_backward(torch::Tensor grad_output, torch::Tensor condition) {
    // grad_a = go * mask; grad_b = go * (1 - mask) in a single fused Level Zero graph.
    std::string key = get_key("where_backward", {grad_output, condition});
    auto arg_g = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad_output),
                                                         get_ov_shape(grad_output));
    auto arg_c = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(condition),
                                                         get_ov_shape(condition));
    auto elem_type = arg_g->get_element_type();
    auto mask = std::make_shared<ov::opset1::Convert>(arg_c, elem_type);
    auto one = ov::opset1::Constant::create(elem_type, ov::Shape{}, {1.0f});
    auto grad_a = std::make_shared<ov::opset1::Multiply>(arg_g, mask);
    auto grad_b = std::make_shared<ov::opset1::Multiply>(
        arg_g, std::make_shared<ov::opset1::Subtract>(one, mask));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{grad_a, grad_b},
                                             ov::ParameterVector{arg_g, arg_c});
    return execute_multi_output_op(key, model, {grad_output, condition});
}

torch::Tensor npu_triu_backward(torch::Tensor grad_output, int64_t diagonal) {
    // Gradient flows only through the kept triangle: triu is its own mask.
    return npu_triu(grad_output, diagonal);
}
