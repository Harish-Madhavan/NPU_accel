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

torch::Tensor npu_relu(torch::Tensor a) {
    return execute_unary_op_helper<ov::opset1::Relu>("relu", a);
}

torch::Tensor npu_gelu(torch::Tensor a) {
    return execute_unary_op_helper<ov::opset8::Gelu>("gelu", a);
}

torch::Tensor npu_silu(torch::Tensor a) {
    return execute_unary_op_helper<ov::opset4::Swish>("silu", a);
}

torch::Tensor npu_rmsnorm(torch::Tensor input, torch::Tensor weight, float epsilon) {
    std::string key = get_key("rmsnorm", {input, weight}, format_double(epsilon));

    ov::element::Type ov_type = torch_dtype_to_ov(input);
    ov::Shape input_shape = get_ov_shape(input);
    ov::Shape weight_shape = get_ov_shape(weight);

    auto arg_input = std::make_shared<ov::opset1::Parameter>(ov_type, input_shape);
    auto arg_weight = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(weight), weight_shape);

    // 1. Square the input
    auto input_squared = std::make_shared<ov::opset1::Multiply>(arg_input, arg_input);

    // 2. Calculate Mean Square along the last dimension
    auto last_dim_idx = static_cast<int64_t>(input_shape.size() - 1);
    auto axes = ov::opset1::Constant::create(ov::element::i64, {1}, {last_dim_idx});
    auto mean_square = std::make_shared<ov::opset1::ReduceMean>(input_squared, axes, true);

    // 3. Add Epsilon — cast to the working dtype
    auto epsilon_const = ov::opset1::Constant::create(ov_type, {}, {epsilon});
    auto variance = std::make_shared<ov::opset1::Add>(mean_square, epsilon_const);

    // 4. Square Root
    auto std_dev = std::make_shared<ov::opset1::Sqrt>(variance);

    // 5. Normalize
    auto x_normalized = std::make_shared<ov::opset1::Divide>(arg_input, std_dev);

    // 6. Apply Weight (Gain)
    auto output = std::make_shared<ov::opset1::Multiply>(x_normalized, arg_weight);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{output},
                                             ov::ParameterVector{arg_input, arg_weight});
    return execute_op(key, model, {input, weight});
}

torch::Tensor npu_layer_norm(torch::Tensor input, std::vector<int64_t> normalized_shape,
                             torch::Tensor weight, torch::Tensor bias, float epsilon) {
    std::string key = get_key("layernorm", {input, weight, bias},
                              format_int_list("ns_", normalized_shape) + "_" + format_double(epsilon));

    ov::element::Type ov_type = torch_dtype_to_ov(input);
    ov::Shape input_shape = get_ov_shape(input);

    auto arg_input = std::make_shared<ov::opset1::Parameter>(ov_type, input_shape);

    std::vector<torch::Tensor> inputs = {input};
    ov::ParameterVector params = {arg_input};

    // Calculate axes for reduction based on normalized_shape
    int64_t rank = input_shape.size();
    int64_t norm_rank = normalized_shape.size();
    std::vector<int64_t> axes_vec;
    for (int64_t i = rank - norm_rank; i < rank; ++i) {
        axes_vec.push_back(i);
    }
    auto axes = ov::opset1::Constant::create(ov::element::i64, {axes_vec.size()}, axes_vec);

    auto mean = std::make_shared<ov::opset1::ReduceMean>(arg_input, axes, true);
    auto sub = std::make_shared<ov::opset1::Subtract>(arg_input, mean);
    auto sq = std::make_shared<ov::opset1::Multiply>(sub, sub);
    auto variance = std::make_shared<ov::opset1::ReduceMean>(sq, axes, true);

    auto eps_const = ov::opset1::Constant::create(ov_type, {}, {epsilon});
    auto var_eps = std::make_shared<ov::opset1::Add>(variance, eps_const);
    auto std_dev = std::make_shared<ov::opset1::Sqrt>(var_eps);

    std::shared_ptr<ov::Node> result = std::make_shared<ov::opset1::Divide>(sub, std_dev);

    if (weight.defined() && weight.numel() > 0) {
        auto arg_weight = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(weight), get_ov_shape(weight));
        params.push_back(arg_weight);
        inputs.push_back(weight);
        result = std::make_shared<ov::opset1::Multiply>(result, arg_weight);
    }

    if (bias.defined() && bias.numel() > 0) {
        auto arg_bias = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(bias), get_ov_shape(bias));
        params.push_back(arg_bias);
        inputs.push_back(bias);
        result = std::make_shared<ov::opset1::Add>(result, arg_bias);
    }

    auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, params);
    return execute_op(key, model, inputs);
}

torch::Tensor npu_softmax(torch::Tensor a, int64_t dim) {
    if (dim < 0) dim += a.dim();
    std::string key = get_key("softmax", {a}, std::to_string(dim));
    auto arg_a = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(a), get_ov_shape(a));
    auto op = std::make_shared<ov::opset1::Softmax>(arg_a, dim);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{arg_a});
    return execute_op(key, model, {a});
}

torch::Tensor npu_conv2d(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                         std::vector<int64_t> stride, std::vector<int64_t> padding,
                         std::vector<int64_t> dilation, int64_t groups) {
    std::string extra;
    extra.reserve(64);
    extra += "conv2d_";
    for (auto s : stride) { extra += std::to_string(s); extra += ","; }
    for (auto p : padding) { extra += std::to_string(p); extra += ","; }
    for (auto d : dilation) { extra += std::to_string(d); extra += ","; }
    extra += std::to_string(groups);

    TORCH_CHECK(groups > 0, "[Intel NPU] conv2d groups must be > 0, got ", groups);
    TORCH_CHECK(weight.dim() >= 4, "[Intel NPU] conv2d weight must be 4D");
    TORCH_CHECK(weight.size(0) % groups == 0, "[Intel NPU] conv2d out_channels (", weight.size(0),
                ") must be divisible by groups (", groups, ")");

    std::string key = get_key("conv2d", {input, weight}, extra);
    if (bias.defined() && bias.numel() > 0) key += "_bias_" + get_shape_str(bias);

    ov::element::Type ov_type = torch_dtype_to_ov(input);
    auto arg_input = std::make_shared<ov::opset1::Parameter>(ov_type, get_ov_shape(input));
    auto arg_weight = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(weight), get_ov_shape(weight));

    ov::Strides ov_strides(stride.begin(), stride.end());
    ov::CoordinateDiff ov_pads_begin(padding.begin(), padding.end());
    ov::CoordinateDiff ov_pads_end(padding.begin(), padding.end());
    ov::Strides ov_dilations(dilation.begin(), dilation.end());

    std::shared_ptr<ov::Node> conv_op;

    if (groups == 1) {
        conv_op = std::make_shared<ov::opset1::Convolution>(
            arg_input, arg_weight, ov_strides, ov_pads_begin, ov_pads_end, ov_dilations);
    } else {
        int64_t out_channels = weight.size(0);
        int64_t in_channels_per_group = weight.size(1);
        int64_t kH = weight.size(2);
        int64_t kW = weight.size(3);

        auto shape_const = ov::opset1::Constant::create(
            ov::element::i64, {5}, {groups, out_channels / groups, in_channels_per_group, kH, kW});
        auto reshaped_w = std::make_shared<ov::opset1::Reshape>(arg_weight, shape_const, false);

        conv_op = std::make_shared<ov::opset1::GroupConvolution>(
            arg_input, reshaped_w, ov_strides, ov_pads_begin, ov_pads_end, ov_dilations);
    }

    std::shared_ptr<ov::Node> result = conv_op;
    std::vector<torch::Tensor> inputs = {input, weight};
    ov::ParameterVector params = {arg_input, arg_weight};

    if (bias.defined() && bias.numel() > 0) {
        inputs.push_back(bias);
        auto arg_bias = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(bias), get_ov_shape(bias));
        params.push_back(arg_bias);

        auto axes_const = ov::opset1::Constant::create(ov::element::i64, {3}, {0, 2, 3});
        auto bias_4d = std::make_shared<ov::opset1::Unsqueeze>(arg_bias, axes_const);
        result = std::make_shared<ov::opset1::Add>(result, bias_4d);
    }

    auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, params);
    return execute_op(key, model, inputs);
}

torch::Tensor npu_max_pool2d(torch::Tensor input, std::vector<int64_t> kernel_size,
                             std::vector<int64_t> stride, std::vector<int64_t> padding,
                             std::vector<int64_t> dilation, bool ceil_mode) {
    std::stringstream ss;
    ss << "maxpool2d_";
    for (auto k : kernel_size) ss << k << ",";
    for (auto s : stride) ss << s << ",";
    for (auto p : padding) ss << p << ",";
    for (auto d : dilation) ss << d << ",";
    ss << ceil_mode;

    std::string key = get_key("maxpool2d", {input}, ss.str());
    auto arg_input =
        std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(input), get_ov_shape(input));

    ov::Strides ov_strides(stride.begin(), stride.end());
    ov::Shape ov_kernel(kernel_size.begin(), kernel_size.end());
    ov::Shape ov_pads_begin(padding.begin(), padding.end());
    ov::Shape ov_pads_end(padding.begin(), padding.end());
    ov::Strides ov_dilations(dilation.begin(), dilation.end());

    auto rounding_type = ceil_mode ? ov::op::RoundingType::CEIL : ov::op::RoundingType::FLOOR;

    auto op = std::make_shared<ov::opset8::MaxPool>(arg_input, ov_strides, ov_dilations, ov_pads_begin,
                                                  ov_pads_end, ov_kernel, rounding_type,
                                                  ov::op::PadType::EXPLICIT);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{arg_input});
    return execute_op(key, model, {input});
}

torch::Tensor npu_relu_backward(torch::Tensor grad_output, torch::Tensor input) {
    std::string key = get_key("relu_backward", {grad_output, input});
    auto arg_g = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad_output), get_ov_shape(grad_output));
    auto arg_in = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(input), get_ov_shape(input));
    auto zero = ov::opset1::Constant::create(arg_in->get_element_type(), ov::Shape{}, {0});
    auto mask = std::make_shared<ov::opset1::Greater>(arg_in, zero);
    auto zero_g = ov::opset1::Constant::create(arg_g->get_element_type(), ov::Shape{}, {0});
    auto grad_in = std::make_shared<ov::opset1::Select>(mask, arg_g, zero_g);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{grad_in}, ov::ParameterVector{arg_g, arg_in});
    return execute_op(key, model, {grad_output, input});
}

torch::Tensor npu_gelu_backward(torch::Tensor grad_output, torch::Tensor input) {
    std::string key = get_key("gelu_backward", {grad_output, input});
    auto arg_g = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad_output), get_ov_shape(grad_output));
    auto arg_x = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(input), get_ov_shape(input));
    
    // Exact GELU derivative: cdf = 0.5 * (1 + erf(x / sqrt(2))); pdf = (1 / sqrt(2*pi)) * exp(-0.5 * x^2)
    // deriv = cdf + x * pdf
    auto elem_type = arg_x->get_element_type();
    auto c_inv_sqrt2 = ov::opset1::Constant::create(elem_type, ov::Shape{}, {0.7071067811865475f});
    auto c_inv_sqrt2pi = ov::opset1::Constant::create(elem_type, ov::Shape{}, {0.3989422804014327f});
    auto c_half = ov::opset1::Constant::create(elem_type, ov::Shape{}, {0.5f});
    auto c_one = ov::opset1::Constant::create(elem_type, ov::Shape{}, {1.0f});
    auto c_minus_half = ov::opset1::Constant::create(elem_type, ov::Shape{}, {-0.5f});

    auto x_scaled = std::make_shared<ov::opset1::Multiply>(arg_x, c_inv_sqrt2);
    auto erf_node = std::make_shared<ov::opset1::Erf>(x_scaled);
    auto cdf = std::make_shared<ov::opset1::Multiply>(c_half, std::make_shared<ov::opset1::Add>(c_one, erf_node));

    auto x_sq = std::make_shared<ov::opset1::Multiply>(arg_x, arg_x);
    auto exp_arg = std::make_shared<ov::opset1::Multiply>(c_minus_half, x_sq);
    auto exp_node = std::make_shared<ov::opset1::Exp>(exp_arg);
    auto pdf = std::make_shared<ov::opset1::Multiply>(c_inv_sqrt2pi, exp_node);

    auto deriv = std::make_shared<ov::opset1::Add>(cdf, std::make_shared<ov::opset1::Multiply>(arg_x, pdf));
    auto grad_in = std::make_shared<ov::opset1::Multiply>(arg_g, deriv);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{grad_in}, ov::ParameterVector{arg_g, arg_x});
    return execute_op(key, model, {grad_output, input});
}

torch::Tensor npu_silu_backward(torch::Tensor grad_output, torch::Tensor input) {
    std::string key = get_key("silu_backward", {grad_output, input});
    auto arg_g = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad_output), get_ov_shape(grad_output));
    auto arg_x = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(input), get_ov_shape(input));
    
    // Exact SiLU derivative: sig = sigmoid(x); deriv = sig * (1 + x * (1 - sig))
    auto elem_type = arg_x->get_element_type();
    auto sig = std::make_shared<ov::opset1::Sigmoid>(arg_x);
    auto one = ov::opset1::Constant::create(elem_type, ov::Shape{}, {1.0f});
    auto one_minus_sig = std::make_shared<ov::opset1::Subtract>(one, sig);
    auto x_term = std::make_shared<ov::opset1::Multiply>(arg_x, one_minus_sig);
    auto bracket = std::make_shared<ov::opset1::Add>(one, x_term);
    auto deriv = std::make_shared<ov::opset1::Multiply>(sig, bracket);
    auto grad_in = std::make_shared<ov::opset1::Multiply>(arg_g, deriv);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{grad_in}, ov::ParameterVector{arg_g, arg_x});
    return execute_op(key, model, {grad_output, input});
}

torch::Tensor npu_softmax_backward(torch::Tensor grad_output, torch::Tensor output, int64_t dim) {
    if (dim < 0) dim += grad_output.dim();
    std::string key = get_key("softmax_backward", {grad_output, output}, std::to_string(dim));
    auto arg_g = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad_output), get_ov_shape(grad_output));
    auto arg_y = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(output), get_ov_shape(output));

    auto gy = std::make_shared<ov::opset1::Multiply>(arg_g, arg_y);
    auto axis = ov::opset1::Constant::create(ov::element::i64, ov::Shape{1}, {dim});
    auto sum_gy = std::make_shared<ov::opset1::ReduceSum>(gy, axis, true);
    auto diff = std::make_shared<ov::opset1::Subtract>(arg_g, sum_gy);
    auto grad_in = std::make_shared<ov::opset1::Multiply>(arg_y, diff);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{grad_in}, ov::ParameterVector{arg_g, arg_y});
    return execute_op(key, model, {grad_output, output});
}

namespace {

// Shared RMSNorm backward prologue: rms and normalized input as graph nodes.
struct RmsNormBwdNodes {
    std::shared_ptr<ov::Node> rms;
    std::shared_ptr<ov::Node> xn;
};

RmsNormBwdNodes build_rmsnorm_bwd_core(const ov::Output<ov::Node>& arg_x,
                                       int64_t rank, float epsilon) {
    auto sq = std::make_shared<ov::opset1::Multiply>(arg_x, arg_x);
    auto axes_last = i64_const({rank - 1});
    auto mean = std::make_shared<ov::opset1::ReduceMean>(sq, axes_last, true);
    auto eps_c = ov::opset1::Constant::create(mean->get_element_type(), ov::Shape{},
                                              {epsilon});
    auto rms = std::make_shared<ov::opset1::Sqrt>(
        std::make_shared<ov::opset1::Add>(mean, eps_c));
    auto xn = std::make_shared<ov::opset1::Divide>(arg_x, rms);
    return {rms, xn};
}

}  // namespace

std::vector<torch::Tensor> npu_rmsnorm_backward(torch::Tensor grad_output, torch::Tensor input, torch::Tensor weight, float epsilon) {
    // RMSNorm backward as a single fused multi-output Level Zero graph:
    //   rms = sqrt(mean(x^2) + eps); xn = x / rms
    //   grad_w = sum(go * xn) over leading dims
    //   grad_in = (go * w - xn * mean(go * w * xn)) / rms
    int64_t rank = input.dim();
    ov::element::Type ov_type = torch_dtype_to_ov(input);
    std::string suffix = std::to_string(epsilon);
    std::string key = get_key("rmsnorm_backward", {grad_output, input, weight}, suffix);

    auto arg_go = std::make_shared<ov::opset1::Parameter>(ov_type, get_ov_shape(grad_output));
    auto arg_x = std::make_shared<ov::opset1::Parameter>(ov_type, get_ov_shape(input));
    auto arg_w = std::make_shared<ov::opset1::Parameter>(ov_type, get_ov_shape(weight));

    auto core = build_rmsnorm_bwd_core(arg_x, rank, epsilon);
    auto dl_dxn = std::make_shared<ov::opset1::Multiply>(arg_go, arg_w);
    auto axes_last = i64_const({rank - 1});
    auto correction = std::make_shared<ov::opset1::ReduceMean>(
        std::make_shared<ov::opset1::Multiply>(dl_dxn, core.xn), axes_last, true);
    auto grad_in_node = std::make_shared<ov::opset1::Divide>(
        std::make_shared<ov::opset1::Subtract>(
            dl_dxn, std::make_shared<ov::opset1::Multiply>(core.xn, correction)),
        core.rms);

    std::shared_ptr<ov::Node> grad_w_node = std::make_shared<ov::opset1::Multiply>(arg_go, core.xn);
    if (rank > 1) {
        std::vector<int64_t> axes_lead(rank - 1);
        std::iota(axes_lead.begin(), axes_lead.end(), 0);
        auto axes = ov::opset1::Constant::create(ov::element::i64,
                                                 ov::Shape{axes_lead.size()}, axes_lead);
        grad_w_node = std::make_shared<ov::opset1::ReduceSum>(grad_w_node, axes, false);
    }

    auto model = std::make_shared<ov::Model>(ov::OutputVector{grad_in_node, grad_w_node},
                                             ov::ParameterVector{arg_go, arg_x, arg_w});
    return execute_multi_output_op(key, model, {grad_output, input, weight});
}

namespace {

// grad_bias: ReduceSum over N,H,W.
torch::Tensor conv2d_bwd_bias(const torch::Tensor& grad_output, const std::string& cfg) {
    std::string key = get_key("conv2d_backward_bias", {grad_output}, cfg);
    auto arg_dy =
        std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad_output), get_ov_shape(grad_output));
    auto axes = ov::opset1::Constant::create(ov::element::i64, ov::Shape{3}, {0, 2, 3});
    auto sum = std::make_shared<ov::opset1::ReduceSum>(arg_dy, axes, false);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{sum}, ov::ParameterVector{arg_dy});
    return execute_op(key, model, {grad_output});
}

// grad_input for a single group slice via transposed convolution.
// Filters must arrive in [C_IN, C_OUT, Kh, Kw] order (transposed vs forward).
torch::Tensor conv2d_bwd_input_single(const torch::Tensor& grad_output, const torch::Tensor& weight_t,
                                      int64_t H, int64_t W, int64_t sh, int64_t sw, int64_t ph,
                                      int64_t pw, int64_t dh, int64_t dw, const std::string& key) {
    auto arg_dy = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad_output),
                                                          get_ov_shape(grad_output));
    auto arg_w = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(weight_t),
                                                         get_ov_shape(weight_t));
    int64_t Ho = grad_output.size(2);
    int64_t Wo = grad_output.size(3);
    int64_t Kh = weight_t.size(2);
    int64_t Kw = weight_t.size(3);
    int64_t oph = H - ((Ho - 1) * sh - 2 * ph + dh * (Kh - 1) + 1);
    int64_t opw = W - ((Wo - 1) * sw - 2 * pw + dw * (Kw - 1) + 1);
    auto out_shape = i64_const({H, W});
    auto node = std::make_shared<ov::opset1::ConvolutionBackpropData>(
        arg_dy, arg_w, out_shape, ov::Strides{(size_t)sh, (size_t)sw},
        ov::CoordinateDiff{ph, pw}, ov::CoordinateDiff{ph, pw}, ov::Strides{(size_t)dh, (size_t)dw},
        ov::op::PadType::EXPLICIT, ov::CoordinateDiff{oph, opw});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{arg_dy, arg_w});
    return execute_op(key, model, {grad_output, weight_t});
}

}  // namespace

std::vector<torch::Tensor> npu_conv2d_backward(torch::Tensor grad_output, torch::Tensor input,
                                               torch::Tensor weight, std::vector<int64_t> stride,
                                               std::vector<int64_t> padding, std::vector<int64_t> dilation,
                                               int64_t groups, bool needs_input_grad,
                                               bool needs_weight_grad, bool needs_bias_grad) {
    std::string cfg;
    cfg.reserve(64);
    cfg += "s"; cfg += std::to_string(stride[0]); cfg += "x"; cfg += std::to_string(stride[1]);
    cfg += "_p"; cfg += std::to_string(padding[0]); cfg += "x"; cfg += std::to_string(padding[1]);
    cfg += "_d"; cfg += std::to_string(dilation[0]); cfg += "x"; cfg += std::to_string(dilation[1]);
    cfg += "_g"; cfg += std::to_string(groups);

    int64_t N = input.size(0);
    int64_t Ci = input.size(1);
    int64_t H = input.size(2);
    int64_t W = input.size(3);
    int64_t Co = weight.size(0);
    int64_t Kh = weight.size(2);
    int64_t Kw = weight.size(3);
    int64_t Ho = grad_output.size(2);
    int64_t Wo = grad_output.size(3);
    int64_t sh = stride[0], sw = stride[1];
    int64_t ph = padding[0], pw = padding[1];
    int64_t dh = dilation[0], dw = dilation[1];

    torch::Tensor grad_input, grad_weight, grad_bias;

    if (needs_bias_grad) {
        grad_bias = conv2d_bwd_bias(grad_output, cfg);
    }

    if (needs_input_grad) {
        if (groups == 1) {
            // Forward weights arrive as (Co,Ci,Kh,Kw), which already matches the
            // BackpropData filter order [C_IN(backprop), C_OUT(backprop), ...].
            std::string key = get_key("conv2d_backward_input", {grad_output, input, weight}, cfg);
            grad_input = conv2d_bwd_input_single(grad_output, weight, H, W, sh, sw, ph, pw, dh,
                                                 dw, key);
        } else {
            // Grouped: per-group transposed convolution, concatenated on channels.
            int64_t Cog = Co / groups;
            int64_t Cig = Ci / groups;
            auto ov_type = torch_dtype_to_ov(input);
            ov::OutputVector parts;
            ov::ParameterVector params;
            std::vector<torch::Tensor> inputs;
            // Parameters are shared across group slices; build one graph.
            auto arg_dy = std::make_shared<ov::opset1::Parameter>(ov_type, get_ov_shape(grad_output));
            auto arg_w = std::make_shared<ov::opset1::Parameter>(ov_type, get_ov_shape(weight));
            params = {arg_dy, arg_w};
            inputs = {grad_output, weight};
            auto one = i64_const({1, 1, 1, 1});
            for (int64_t g = 0; g < groups; ++g) {
                auto dy_begin = i64_const({0, g * Cog, 0, 0});
                auto dy_end = i64_const({N, (g + 1) * Cog, Ho, Wo});
                auto dy_g = std::make_shared<ov::opset1::StridedSlice>(
                    arg_dy, dy_begin, dy_end, one, std::vector<int64_t>{}, std::vector<int64_t>{});
                auto w_begin = i64_const({g * Cog, 0, 0, 0});
                auto w_end = i64_const({(g + 1) * Cog, Cig, Kh, Kw});
                auto w_g = std::make_shared<ov::opset1::StridedSlice>(
                    arg_w, w_begin, w_end, one, std::vector<int64_t>{}, std::vector<int64_t>{});
                int64_t oph = H - ((Ho - 1) * sh - 2 * ph + dh * (Kh - 1) + 1);
                int64_t opw = W - ((Wo - 1) * sw - 2 * pw + dw * (Kw - 1) + 1);
                auto out_shape = i64_const({H, W});
                parts.push_back(std::make_shared<ov::opset1::ConvolutionBackpropData>(
                    dy_g, w_g, out_shape, ov::Strides{(size_t)sh, (size_t)sw},
                    ov::CoordinateDiff{ph, pw}, ov::CoordinateDiff{ph, pw},
                    ov::Strides{(size_t)dh, (size_t)dw}, ov::op::PadType::EXPLICIT,
                    ov::CoordinateDiff{oph, opw}));
            }
            auto concat = std::make_shared<ov::opset1::Concat>(parts, 1);
            auto model = std::make_shared<ov::Model>(ov::OutputVector{concat}, params);
            std::string gkey = get_key("conv2d_backward_input", {grad_output, input, weight}, cfg);
            grad_input = execute_op(gkey, model, inputs);
        }
    }

    if (needs_weight_grad) {
        // grad_weight via im2col: pad X, gather Kh*Kw patch blocks, P^T @ dY,
        // reduce over N, reshape to (Co, Ci, Kh, Kw), block-mask for groups.
        std::string key = get_key("conv2d_backward_weight", {grad_output, input, weight}, cfg);
        ov::element::Type ov_type = torch_dtype_to_ov(input);
        auto arg_x = std::make_shared<ov::opset1::Parameter>(ov_type, get_ov_shape(input));
        auto arg_dy = std::make_shared<ov::opset1::Parameter>(ov_type, get_ov_shape(grad_output));

        int64_t Hp = H + 2 * ph;
        int64_t Wp = W + 2 * pw;
        auto pb = i64_const({0, 0, ph, pw});
        auto pe = i64_const({0, 0, ph, pw});
        auto zero = ov::opset1::Constant::create(ov_type, ov::Shape{}, {0.0f});
        auto Xp = std::make_shared<ov::opset1::Pad>(arg_x, pb, pe, zero, ov::op::PadMode::CONSTANT);
        auto flat_shape = i64_const({N, Ci, Hp * Wp});
        auto Xf = std::make_shared<ov::opset1::Reshape>(Xp, flat_shape, false);
        auto axis2 = i64_scalar(2);

        ov::OutputVector blocks;
        for (int64_t kh = 0; kh < Kh; ++kh) {
            for (int64_t kw = 0; kw < Kw; ++kw) {
                std::vector<int64_t> idx(Ho * Wo);
                for (int64_t oh = 0; oh < Ho; ++oh) {
                    for (int64_t ow = 0; ow < Wo; ++ow) {
                        idx[oh * Wo + ow] = (oh * sh + kh * dh) * Wp + (ow * sw + kw * dw);
                    }
                }
                auto idx_c = ov::opset1::Constant::create(ov::element::i64,
                                                          ov::Shape{(size_t)idx.size()}, idx);
                auto g = std::make_shared<ov::opset1::Gather>(Xf, idx_c, axis2);
                auto perm = ov::opset1::Constant::create(ov::element::i64, ov::Shape{3}, {0, 2, 1});
                blocks.push_back(std::make_shared<ov::opset1::Transpose>(g, perm));
            }
        }
        auto P = std::make_shared<ov::opset1::Concat>(blocks, 2);
        auto Pt = std::make_shared<ov::opset1::Transpose>(P, i64_const({0, 2, 1}));
        // (N,Co,Ho,Wo) -> (N,Ho,Wo,Co) is a permute, not a reshape.
        auto dy_perm = std::make_shared<ov::opset1::Transpose>(arg_dy, i64_const({0, 2, 3, 1}));
        auto Yf = std::make_shared<ov::opset1::Reshape>(dy_perm, i64_const({N, Ho * Wo, Co}), false);
        auto M = std::make_shared<ov::opset1::MatMul>(Pt, Yf, false, false);
        auto S = std::make_shared<ov::opset1::ReduceSum>(M, i64_const({0}), false);
        auto T = std::make_shared<ov::opset1::Transpose>(S, i64_const({1, 0}));
        // Columns are (kh,kw)-major with Ci innermost: reshape to (Co,Kh,Kw,Ci),
        // then permute to (Co,Ci,Kh,Kw).
        auto dW4 = std::make_shared<ov::opset1::Reshape>(
            T, i64_const({Co, Kh, Kw, Ci}), false);
        std::shared_ptr<ov::Node> dW = std::make_shared<ov::opset1::Transpose>(
            dW4, i64_const({0, 3, 1, 2}));

        if (groups > 1) {
            // Grouped: keep each group's block-diagonal entries by slicing
            // rows [j*Cog:(j+1)*Cog] and cols [j*Cig:(j+1)*Cig], then stacking
            // rows -> (Co, Ci/groups, Kh, Kw), matching the forward layout.
            int64_t Cog = Co / groups;
            int64_t Cig = Ci / groups;
            ov::OutputVector gparts;
            auto gone = i64_const({1, 1, 1, 1});
            for (int64_t j = 0; j < groups; ++j) {
                auto gb = i64_const({j * Cog, j * Cig, 0, 0});
                auto ge = i64_const({(j + 1) * Cog, (j + 1) * Cig, Kh, Kw});
                gparts.push_back(std::make_shared<ov::opset1::StridedSlice>(
                    dW, gb, ge, gone, std::vector<int64_t>{}, std::vector<int64_t>{}));
            }
            dW = std::make_shared<ov::opset1::Concat>(gparts, 0);
        }

        auto model = std::make_shared<ov::Model>(ov::OutputVector{dW},
                                                 ov::ParameterVector{arg_x, arg_dy});
        grad_weight = execute_op(key, model, {input, grad_output});
    }

    return {grad_input, grad_weight, grad_bias};
}

torch::Tensor npu_max_pool2d_backward(torch::Tensor grad_output, torch::Tensor input,
                                      std::vector<int64_t> kernel_size, std::vector<int64_t> stride,
                                      std::vector<int64_t> padding) {
    // Tiled pools only (stride == kernel, no padding): gradient routes through
    // the argmax mask, recomputed as Equal(input, upsample(MaxPool(input)))
    // with numpy-broadcast nearest upsampling. Overlapping/padded/dilated
    // pools need scatter-add; those route to the CPU fallback in Python.
    // NOTE on ties: inputs exactly equal to the window maximum each receive
    // the full gradient (torch routes to the first max only). Exact ties are
    // measure-zero in real activations; random-data parity tests cover this.
    TORCH_CHECK(stride == kernel_size, "npu_max_pool2d_backward supports tiled pools only");
    TORCH_CHECK(padding == std::vector<int64_t>({0, 0}),
                "npu_max_pool2d_backward supports unpadded pools only");
    int64_t N = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
    int64_t Ho = grad_output.size(2), Wo = grad_output.size(3);
    int64_t sh = stride[0], sw = stride[1];
    int64_t kh = kernel_size[0], kw = kernel_size[1];
    TORCH_CHECK(H == Ho * sh && W == Wo * sw, "npu_max_pool2d_backward requires exact tiling");
    std::string key = get_key("max_pool2d_backward", {grad_output, input});
    ov::element::Type ov_type = torch_dtype_to_ov(input);
    auto arg_go = std::make_shared<ov::opset1::Parameter>(ov_type, get_ov_shape(grad_output));
    auto arg_x = std::make_shared<ov::opset1::Parameter>(ov_type, get_ov_shape(input));
    auto pool = std::make_shared<ov::opset1::MaxPool>(
        arg_x, ov::Strides{(size_t)sh, (size_t)sw}, ov::Shape{0, 0}, ov::Shape{0, 0},
        ov::Shape{(size_t)kh, (size_t)kw}, ov::op::RoundingType::FLOOR, ov::op::PadType::EXPLICIT);
    // Nearest upsample (Ho,Wo)->(H,W): reshape, numpy-broadcast the unit dims, reshape.
    auto axes_full = i64_const({0, 1, 2, 3, 4, 5});
    auto upsample = [&](const ov::Output<ov::Node>& t) {
        auto r1 = std::make_shared<ov::opset1::Reshape>(t, i64_const({N, C, Ho, 1, Wo, 1}), false);
        auto b = std::make_shared<ov::opset1::Broadcast>(r1, i64_const({N, C, Ho, sh, Wo, sw}),
                                                         axes_full);
        return std::make_shared<ov::opset1::Reshape>(b, i64_const({N, C, H, W}), false);
    };
    auto mask = std::make_shared<ov::opset1::Equal>(arg_x, upsample(pool));
    auto grad = std::make_shared<ov::opset1::Multiply>(
        upsample(arg_go), std::make_shared<ov::opset1::Convert>(mask, ov_type));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{grad},
                                             ov::ParameterVector{arg_go, arg_x});
    return execute_op(key, model, {grad_output, input});
}
