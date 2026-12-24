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

torch::Tensor npu_matmul(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.dim() >= 2 && b.dim() >= 2, "Tensors must be at least 2D for matmul");
    return execute_binary_op_helper<ov::opset1::MatMul>("matmul", a, b);
}

torch::Tensor npu_linear(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    // Linear: y = x * W^T + b
    bool has_bias = bias.defined() && bias.numel() > 0;
    std::string key = get_key("linear", {input, weight}, has_bias ? ("_bias_" + get_shape_str(bias)) : "");

    ov::element::Type ov_in_type = torch_dtype_to_ov(input);
    ov::element::Type ov_w_type = torch_dtype_to_ov(weight);
    ov::Shape shape_in = get_ov_shape(input);
    ov::Shape shape_w = get_ov_shape(weight);

    auto arg_in = std::make_shared<ov::opset1::Parameter>(ov_in_type, shape_in);
    auto arg_w = std::make_shared<ov::opset1::Parameter>(ov_w_type, shape_w);

    std::shared_ptr<ov::Node> weight_node = arg_w;
    if (ov_in_type != ov_w_type) {
        // Convert weight to input type (triggers W8A16 hardware acceleration on NPU if weight is
        // i8)
        weight_node = std::make_shared<ov::opset1::Convert>(arg_w, ov_in_type);
    }

    auto matmul = std::make_shared<ov::opset1::MatMul>(arg_in, weight_node, false, true);

    std::shared_ptr<ov::Node> result = matmul;
    ov::ParameterVector params = {arg_in, arg_w};
    std::vector<torch::Tensor> inputs = {input, weight};

    if (has_bias) {
        auto arg_b = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(bias), get_ov_shape(bias));
        result = std::make_shared<ov::opset1::Add>(result, arg_b);
        params.push_back(arg_b);
        inputs.push_back(bias);
    }

    auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, params);
    return execute_op(key, model, inputs);
}

torch::Tensor npu_scaled_dot_product_attention(torch::Tensor query, torch::Tensor key,
                                               torch::Tensor value, torch::Tensor attn_mask,
                                               double dropout_p, bool is_causal, double scale) {
    std::string extra;
    extra.reserve(64);
    extra += "sdpa_";
    extra += is_causal ? "1_" : "0_";
    extra += format_double(scale);
    extra += "_";
    if (attn_mask.defined() && attn_mask.numel() > 0) extra += "mask_";

    std::vector<torch::Tensor> key_inputs = {query, key, value};
    if (attn_mask.defined() && attn_mask.numel() > 0) key_inputs.push_back(attn_mask);

    std::string op_key = get_key("sdpa", key_inputs, extra);

    auto arg_q = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(query), get_ov_shape(query));
    auto arg_k = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(key), get_ov_shape(key));
    auto arg_v = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(value), get_ov_shape(value));

    ov::ParameterVector params = {arg_q, arg_k, arg_v};
    std::vector<torch::Tensor> inputs = {query, key, value};

    std::shared_ptr<ov::Node> arg_mask = nullptr;
    if (attn_mask.defined() && attn_mask.numel() > 0) {
        auto p_mask = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(attn_mask), get_ov_shape(attn_mask));
        arg_mask = p_mask;
        params.push_back(p_mask);
        inputs.push_back(attn_mask);
    }

    std::shared_ptr<ov::Node> arg_scale = nullptr;
    if (scale > 0) {
        arg_scale = ov::opset1::Constant::create(ov::element::f32, {}, {scale});
    }

    std::shared_ptr<ov::Node> op;
    if (arg_mask && arg_scale) {
        op = std::make_shared<ov::opset13::ScaledDotProductAttention>(arg_q, arg_k, arg_v, arg_mask,
                                                                      arg_scale, is_causal);
    } else if (arg_mask && !arg_scale) {
        op = std::make_shared<ov::opset13::ScaledDotProductAttention>(arg_q, arg_k, arg_v, arg_mask,
                                                                      is_causal);
    } else if (!arg_mask && arg_scale) {
        arg_mask = ov::opset1::Constant::create(ov::element::f32, {}, {0.0f});
        op = std::make_shared<ov::opset13::ScaledDotProductAttention>(arg_q, arg_k, arg_v, arg_mask,
                                                                      arg_scale, is_causal);
    } else {
        op = std::make_shared<ov::opset13::ScaledDotProductAttention>(arg_q, arg_k, arg_v,
                                                                      is_causal);
    }

    auto model = std::make_shared<ov::Model>(ov::OutputVector{op}, params);
    return execute_op(op_key, model, inputs);
}

torch::Tensor npu_quantized_linear(torch::Tensor input, torch::Tensor weight, torch::Tensor scale,
                                   torch::Tensor zero_point, torch::Tensor bias) {
    bool has_zp = zero_point.defined() && zero_point.numel() > 0;
    bool has_bias = bias.defined() && bias.numel() > 0;

    std::string key = get_key("quantized_linear", {input, weight, scale},
                              (has_zp ? "_zp" : "") + std::string(has_bias ? "_bias" : ""));

    ov::element::Type ov_in_type = torch_dtype_to_ov(input);
    ov::element::Type ov_w_type = torch_dtype_to_ov(weight);
    ov::element::Type ov_scale_type = torch_dtype_to_ov(scale);

    ov::Shape shape_in = get_ov_shape(input);
    ov::Shape shape_w = get_ov_shape(weight);
    ov::Shape shape_scale = get_ov_shape(scale);

    auto arg_in = std::make_shared<ov::opset1::Parameter>(ov_in_type, shape_in);
    auto arg_w = std::make_shared<ov::opset1::Parameter>(ov_w_type, shape_w);
    auto arg_scale = std::make_shared<ov::opset1::Parameter>(ov_scale_type, shape_scale);

    bool is_int4 = (weight.scalar_type() == torch::kByte && weight.dim() == 2 &&
                    weight.size(1) == input.size(-1) / 2);

    // 1. Convert/unpack weight to the input floating precision (e.g., f16 or f32)
    std::shared_ptr<ov::Node> weight_float;
    if (is_int4) {
        auto w_cast = std::make_shared<ov::opset1::Convert>(arg_w, ov_in_type);
        auto scale_16 = ov::opset1::Constant::create(ov_in_type, {}, {16.0});

        auto w_div = std::make_shared<ov::opset1::Divide>(w_cast, scale_16);
        auto w_odd = std::make_shared<ov::opset1::Floor>(w_div);

        auto w_odd_mul = std::make_shared<ov::opset1::Multiply>(w_odd, scale_16);
        auto w_even = std::make_shared<ov::opset1::Subtract>(w_cast, w_odd_mul);

        int64_t c_out = shape_w[0];
        int64_t c_in_half = shape_w[1];
        auto reshape_3d = ov::opset1::Constant::create(ov::element::i64, {3},
                                                       std::vector<int64_t>{c_out, c_in_half, 1});
        auto w_even_3d = std::make_shared<ov::opset1::Reshape>(w_even, reshape_3d, false);
        auto w_odd_3d = std::make_shared<ov::opset1::Reshape>(w_odd, reshape_3d, false);

        auto w_concat =
            std::make_shared<ov::opset1::Concat>(ov::NodeVector{w_even_3d, w_odd_3d}, 2);

        auto final_shape = ov::opset1::Constant::create(ov::element::i64, {2},
                                                        std::vector<int64_t>{c_out, c_in_half * 2});
        weight_float = std::make_shared<ov::opset1::Reshape>(w_concat, final_shape, false);
    } else {
        weight_float = std::make_shared<ov::opset1::Convert>(arg_w, ov_in_type);
    }

    ov::ParameterVector params = {arg_in, arg_w, arg_scale};
    std::vector<torch::Tensor> inputs = {input, weight, scale};

    // 2. Subtract zero point if defined
    if (has_zp) {
        ov::element::Type ov_zp_type = torch_dtype_to_ov(zero_point);
        auto arg_zp = std::make_shared<ov::opset1::Parameter>(ov_zp_type, get_ov_shape(zero_point));

        std::shared_ptr<ov::Node> zp_node = arg_zp;
        if (ov_zp_type != ov_in_type) {
            zp_node = std::make_shared<ov::opset1::Convert>(arg_zp, ov_in_type);
        }

        weight_float = std::make_shared<ov::opset1::Subtract>(weight_float, zp_node);
        params.push_back(arg_zp);
        inputs.push_back(zero_point);
    }

    // 3. Multiply by dequantization scale
    std::shared_ptr<ov::Node> scale_node = arg_scale;
    if (ov_scale_type != ov_in_type) {
        scale_node = std::make_shared<ov::opset1::Convert>(arg_scale, ov_in_type);
    }
    weight_float = std::make_shared<ov::opset1::Multiply>(weight_float, scale_node);

    // 4. Perform MatMul with transposed weights: y = x * W^T
    auto matmul = std::make_shared<ov::opset1::MatMul>(arg_in, weight_float, false, true);

    std::shared_ptr<ov::Node> result = matmul;

    // 5. Add bias if defined
    if (has_bias) {
        auto arg_bias = std::make_shared<ov::opset1::Parameter>(ov_in_type, get_ov_shape(bias));
        result = std::make_shared<ov::opset1::Add>(result, arg_bias);
        params.push_back(arg_bias);
        inputs.push_back(bias);
    }

    auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, params);
    return execute_op(key, model, inputs);
}

std::vector<torch::Tensor> npu_matmul_backward(torch::Tensor grad_output, torch::Tensor a, torch::Tensor b) {
    auto a_dim = a.dim();
    auto b_dim = b.dim();

    if (a_dim >= 2 && b_dim >= 2 && a_dim == b_dim && grad_output.dim() == a_dim) {
        std::string key = get_key("matmul_backward", {grad_output, a, b});
        auto ov_g_type = torch_dtype_to_ov(grad_output);
        auto ov_a_type = torch_dtype_to_ov(a);
        auto ov_b_type = torch_dtype_to_ov(b);

        auto arg_g = std::make_shared<ov::opset1::Parameter>(ov_g_type, get_ov_shape(grad_output));
        auto arg_a = std::make_shared<ov::opset1::Parameter>(ov_a_type, get_ov_shape(a));
        auto arg_b = std::make_shared<ov::opset1::Parameter>(ov_b_type, get_ov_shape(b));

        // grad_a = grad_output @ b^T
        auto grad_a = std::make_shared<ov::opset1::MatMul>(arg_g, arg_b, false, true);
        // grad_b = a^T @ grad_output
        auto grad_b = std::make_shared<ov::opset1::MatMul>(arg_a, arg_g, true, false);

        auto model = std::make_shared<ov::Model>(
            ov::OutputVector{grad_a, grad_b},
            ov::ParameterVector{arg_g, arg_a, arg_b}
        );
        return execute_multi_output_op(key, model, {grad_output, a, b});
    }

    std::vector<int64_t> perm_a(a_dim);
    for (int64_t i = 0; i < a_dim; ++i) perm_a[i] = i;
    if (a_dim >= 2) std::swap(perm_a[a_dim - 1], perm_a[a_dim - 2]);

    std::vector<int64_t> perm_b(b_dim);
    for (int64_t i = 0; i < b_dim; ++i) perm_b[i] = i;
    if (b_dim >= 2) std::swap(perm_b[b_dim - 1], perm_b[b_dim - 2]);

    auto b_t = (b_dim >= 2) ? npu_transpose(b, perm_b) : b;
    auto a_t = (a_dim >= 2) ? npu_transpose(a, perm_a) : a;

    auto grad_a = npu_matmul(grad_output, b_t);
    auto grad_b = npu_matmul(a_t, grad_output);
    return {grad_a, grad_b};
}

std::vector<torch::Tensor> npu_linear_backward(torch::Tensor grad_output, torch::Tensor input, torch::Tensor weight,
                                               bool needs_input_grad, bool needs_weight_grad, bool needs_bias_grad) {
    torch::Tensor grad_input, grad_weight, grad_bias;
    if (needs_input_grad) {
        grad_input = npu_matmul(grad_output, weight);
    }
    if (needs_weight_grad) {
        auto grad_out_2d = grad_output.reshape({-1, grad_output.size(-1)});
        auto in_2d = input.reshape({-1, input.size(-1)});
        grad_weight = npu_matmul(grad_out_2d.t(), in_2d);
    }
    if (needs_bias_grad) {
        auto grad_out_2d = grad_output.reshape({-1, grad_output.size(-1)});
        std::string key = get_key("linear_backward_bias", {grad_out_2d});
        auto arg_dy = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad_out_2d), get_ov_shape(grad_out_2d));
        auto axes = ov::opset1::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto sum = std::make_shared<ov::opset1::ReduceSum>(arg_dy, axes, false);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{sum}, ov::ParameterVector{arg_dy});
        grad_bias = execute_op(key, model, {grad_out_2d});
    }
    return {grad_input, grad_weight, grad_bias};
}

namespace {
// Transpose the last two dimensions via the NPU transpose kernel.
torch::Tensor transpose_last2(const torch::Tensor& t) {
    int64_t rank = t.dim();
    std::vector<int64_t> perm(rank);
    for (int64_t i = 0; i < rank; ++i) perm[i] = i;
    if (rank >= 2) std::swap(perm[rank - 1], perm[rank - 2]);
    return npu_transpose(t, perm);
}
}  // namespace

std::vector<torch::Tensor> npu_scaled_dot_product_attention_backward(torch::Tensor grad_output,
                                                                      torch::Tensor query, torch::Tensor key,
                                                                      torch::Tensor value, torch::Tensor attn_mask,
                                                                      double dropout_p, bool is_causal, double scale) {
    (void)dropout_p;  // Forward applies no dropout, so there is nothing to differentiate through.
    int64_t Sq = query.size(-2);
    int64_t Sk = key.size(-2);
    int64_t E = query.size(-1);
    double eff_scale = scale > 0.0 ? scale : 1.0 / std::sqrt(static_cast<double>(E));

    // Recompute attention probabilities exactly as forward:
    // S = Q @ K^T * scale (+ mask) (+ causal mask); P = softmax(S).
    auto s = npu_matmul(query, transpose_last2(key));
    s = mul_scalar(s, eff_scale);
    if (attn_mask.defined() && attn_mask.numel() > 0) {
        s = npu_add(s, attn_mask);
    }
    if (is_causal) {
        // Additive lower-triangular mask: key j visible when j <= i + (Sk - Sq).
        auto rows = torch::arange(Sq, torch::TensorOptions().dtype(torch::kLong)).unsqueeze(1);
        auto cols = torch::arange(Sk, torch::TensorOptions().dtype(torch::kLong)).unsqueeze(0);
        auto allowed = cols <= (rows + (Sk - Sq));
        auto zero = torch::tensor(0.0, query.options());
        auto neg_inf = torch::tensor(-std::numeric_limits<float>::infinity(), query.options());
        s = npu_add(s, torch::where(allowed, zero, neg_inf));
    }
    auto p = npu_softmax(s, -1);

    // Softmax-Jacobian chain rule with Level Zero MatMul/elementwise kernels:
    // dV = P^T @ dO; dP = dO @ V^T; dS = P * (dP - sum(dP * P)); dQ = dS @ K; dK = dS^T @ Q.
    // NOTE: S carries the attention scale (S = Q@K^T * scale), so dQ/dK must be
    // scaled once more by eff_scale (dV/dP/dS need no extra factor).
    auto dv = npu_matmul(transpose_last2(p), grad_output);
    auto dp = npu_matmul(grad_output, transpose_last2(value));
    auto dp_p = npu_mul(dp, p);
    auto sum = mul_scalar(npu_mean(dp_p, {dp_p.dim() - 1}, true), static_cast<double>(Sk));
    auto ds = npu_mul(p, npu_sub(dp, sum));
    auto dq = mul_scalar(npu_matmul(ds, key), eff_scale);
    auto dk = mul_scalar(npu_matmul(transpose_last2(ds), query), eff_scale);
    return {dq, dk, dv};
}
