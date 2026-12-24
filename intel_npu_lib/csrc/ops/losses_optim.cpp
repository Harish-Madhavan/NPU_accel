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

torch::Tensor npu_mse_loss(torch::Tensor pred, torch::Tensor target, int64_t reduction) {
    std::string key = get_key("mse_loss", {pred, target}, std::to_string(reduction));
    auto arg_p = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(pred), get_ov_shape(pred));
    auto arg_t = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(target), get_ov_shape(target));
    auto diff = std::make_shared<ov::opset1::Subtract>(arg_p, arg_t);
    auto sq = std::make_shared<ov::opset1::Multiply>(diff, diff);
    std::shared_ptr<ov::Node> result = sq;
    if (reduction == 1) {
        std::vector<int64_t> axes(pred.dim());
        std::iota(axes.begin(), axes.end(), 0);
        auto axes_c = ov::opset1::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
        result = std::make_shared<ov::opset1::ReduceMean>(sq, axes_c, false);
    } else if (reduction == 2) {
        std::vector<int64_t> axes(pred.dim());
        std::iota(axes.begin(), axes.end(), 0);
        auto axes_c = ov::opset1::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
        result = std::make_shared<ov::opset1::ReduceSum>(sq, axes_c, false);
    }
    auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{arg_p, arg_t});
    return execute_op(key, model, {pred, target});
}

torch::Tensor npu_mse_loss_backward(torch::Tensor grad_output, torch::Tensor pred, torch::Tensor target, int64_t reduction) {
    std::string key = get_key("mse_loss_backward", {grad_output, pred, target}, std::to_string(reduction));
    auto arg_g = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad_output), get_ov_shape(grad_output));
    auto arg_p = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(pred), get_ov_shape(pred));
    auto arg_t = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(target), get_ov_shape(target));
    auto diff = std::make_shared<ov::opset1::Subtract>(arg_p, arg_t);
    
    float scale_val = 2.0f;
    if (reduction == 1) {
        scale_val = 2.0f / static_cast<float>(pred.numel());
    }
    auto scale = ov::opset1::Constant::create(arg_p->get_element_type(), ov::Shape{}, {scale_val});
    auto grad = std::make_shared<ov::opset1::Multiply>(std::make_shared<ov::opset1::Multiply>(scale, diff), arg_g);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{grad}, ov::ParameterVector{arg_g, arg_p, arg_t});
    return execute_op(key, model, {grad_output, pred, target});
}

torch::Tensor npu_cross_entropy_loss(torch::Tensor pred, torch::Tensor target, int64_t reduction) {
    std::string key = get_key("cross_entropy_loss", {pred, target}, std::to_string(reduction));
    auto arg_p = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(pred), get_ov_shape(pred));
    auto arg_t = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(target), get_ov_shape(target));

    auto log_sm = std::make_shared<ov::opset5::LogSoftmax>(arg_p, -1);

    std::shared_ptr<ov::Node> nll;
    if (target.dim() == pred.dim()) {
        auto prod = std::make_shared<ov::opset1::Multiply>(arg_t, log_sm);
        auto neg_one = ov::opset1::Constant::create(arg_p->get_element_type(), ov::Shape{}, {-1.0f});
        auto axes_c = ov::opset1::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        nll = std::make_shared<ov::opset1::Multiply>(
            neg_one,
            std::make_shared<ov::opset1::ReduceSum>(prod, axes_c, false)
        );
    } else {
        int64_t num_classes = pred.size(-1);
        auto depth_c = ov::opset1::Constant::create(ov::element::i64, ov::Shape{}, {num_classes});
        auto on_c = ov::opset1::Constant::create(arg_p->get_element_type(), ov::Shape{}, {1.0f});
        auto off_c = ov::opset1::Constant::create(arg_p->get_element_type(), ov::Shape{}, {0.0f});
        auto one_hot = std::make_shared<ov::opset1::OneHot>(arg_t, depth_c, on_c, off_c, -1);

        auto prod = std::make_shared<ov::opset1::Multiply>(one_hot, log_sm);
        auto neg_one = ov::opset1::Constant::create(arg_p->get_element_type(), ov::Shape{}, {-1.0f});
        auto axes_c = ov::opset1::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        nll = std::make_shared<ov::opset1::Multiply>(
            neg_one,
            std::make_shared<ov::opset1::ReduceSum>(prod, axes_c, false)
        );
    }

    std::shared_ptr<ov::Node> result = nll;
    if (reduction == 1) {
        std::vector<int64_t> axes(target.dim());
        std::iota(axes.begin(), axes.end(), 0);
        auto axes_c = ov::opset1::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
        result = std::make_shared<ov::opset1::ReduceMean>(nll, axes_c, false);
    } else if (reduction == 2) {
        std::vector<int64_t> axes(target.dim());
        std::iota(axes.begin(), axes.end(), 0);
        auto axes_c = ov::opset1::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
        result = std::make_shared<ov::opset1::ReduceSum>(nll, axes_c, false);
    }

    auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{arg_p, arg_t});
    return execute_op(key, model, {pred, target});
}

torch::Tensor npu_cross_entropy_loss_backward(torch::Tensor grad_output, torch::Tensor pred, torch::Tensor target, int64_t reduction) {
    std::string key = get_key("cross_entropy_loss_backward", {grad_output, pred, target}, std::to_string(reduction));
    auto arg_g = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad_output), get_ov_shape(grad_output));
    auto arg_p = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(pred), get_ov_shape(pred));
    auto arg_t = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(target), get_ov_shape(target));

    auto sm = std::make_shared<ov::opset1::Softmax>(arg_p, -1);

    std::shared_ptr<ov::Node> target_one_hot;
    if (target.dim() == pred.dim()) {
        target_one_hot = arg_t;
    } else {
        int64_t num_classes = pred.size(-1);
        auto depth_c = ov::opset1::Constant::create(ov::element::i64, ov::Shape{}, {num_classes});
        auto on_c = ov::opset1::Constant::create(arg_p->get_element_type(), ov::Shape{}, {1.0f});
        auto off_c = ov::opset1::Constant::create(arg_p->get_element_type(), ov::Shape{}, {0.0f});
        target_one_hot = std::make_shared<ov::opset1::OneHot>(arg_t, depth_c, on_c, off_c, -1);
    }

    auto diff = std::make_shared<ov::opset1::Subtract>(sm, target_one_hot);

    std::shared_ptr<ov::Node> scaled_diff = diff;
    if (reduction == 1) {
        int64_t denom = (target.dim() == pred.dim())
                            ? (target.numel() / std::max<int64_t>(pred.size(-1), 1))
                            : target.numel();
        float n_val = static_cast<float>(denom > 0 ? denom : 1);
        auto scale_c = ov::opset1::Constant::create(arg_p->get_element_type(), ov::Shape{}, {1.0f / n_val});
        scaled_diff = std::make_shared<ov::opset1::Multiply>(diff, scale_c);
    }

    auto grad = std::make_shared<ov::opset1::Multiply>(scaled_diff, arg_g);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{grad}, ov::ParameterVector{arg_g, arg_p, arg_t});
    return execute_op(key, model, {grad_output, pred, target});
}

torch::Tensor npu_l1_loss(torch::Tensor pred, torch::Tensor target, int64_t reduction) {
    std::string key = get_key("l1_loss", {pred, target}, std::to_string(reduction));
    auto arg_p = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(pred), get_ov_shape(pred));
    auto arg_t = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(target), get_ov_shape(target));

    auto diff = std::make_shared<ov::opset1::Subtract>(arg_p, arg_t);
    auto abs_diff = std::make_shared<ov::opset1::Abs>(diff);

    std::shared_ptr<ov::Node> result = abs_diff;
    if (reduction == 1) {
        std::vector<int64_t> axes(pred.dim());
        std::iota(axes.begin(), axes.end(), 0);
        auto axes_c = ov::opset1::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
        result = std::make_shared<ov::opset1::ReduceMean>(abs_diff, axes_c, false);
    } else if (reduction == 2) {
        std::vector<int64_t> axes(pred.dim());
        std::iota(axes.begin(), axes.end(), 0);
        auto axes_c = ov::opset1::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
        result = std::make_shared<ov::opset1::ReduceSum>(abs_diff, axes_c, false);
    }

    auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{arg_p, arg_t});
    return execute_op(key, model, {pred, target});
}

torch::Tensor npu_l1_loss_backward(torch::Tensor grad_output, torch::Tensor pred, torch::Tensor target, int64_t reduction) {
    std::string key = get_key("l1_loss_backward", {grad_output, pred, target}, std::to_string(reduction));
    auto arg_g = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad_output), get_ov_shape(grad_output));
    auto arg_p = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(pred), get_ov_shape(pred));
    auto arg_t = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(target), get_ov_shape(target));

    auto diff = std::make_shared<ov::opset1::Subtract>(arg_p, arg_t);
    auto sgn = std::make_shared<ov::opset1::Sign>(diff);

    std::shared_ptr<ov::Node> scaled_sgn = sgn;
    if (reduction == 1) {
        float n_val = static_cast<float>(pred.numel());
        auto scale_c = ov::opset1::Constant::create(arg_p->get_element_type(), ov::Shape{}, {1.0f / n_val});
        scaled_sgn = std::make_shared<ov::opset1::Multiply>(sgn, scale_c);
    }

    auto grad = std::make_shared<ov::opset1::Multiply>(scaled_sgn, arg_g);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{grad}, ov::ParameterVector{arg_g, arg_p, arg_t});
    return execute_op(key, model, {grad_output, pred, target});
}

static std::vector<torch::Tensor> npu_adam_step_impl(torch::Tensor param, torch::Tensor grad,
                                                     torch::Tensor exp_avg, torch::Tensor exp_avg_sq,
                                                     double lr, double beta1, double beta2, double eps,
                                                     double weight_decay, int64_t step,
                                                     bool decoupled_weight_decay) {
    TORCH_CHECK(step >= 1, "[Intel NPU] Adam step must be >= 1, got ", step);
    const std::string op_name = decoupled_weight_decay ? "adamw_step" : "adam_step";
    // Cache by tensor shapes/dtypes and static hyperparams (beta1, beta2, eps, weight_decay presence);
    // step-varying bias corrections, lr, and decoupled decay factor are passed as 0-D scalar Parameters
    // so the compiled NPU graph is reused across all training steps and lr schedules.
    std::string extra = format_double(beta1) + "_" +
                        format_double(beta2) + "_" + format_double(eps) + "_" +
                        (decoupled_weight_decay ? "1_" : (format_double(weight_decay) + "_")) +
                        (weight_decay != 0.0 ? "wd" : "nowd");
    std::string key = get_key(op_name, {param, grad, exp_avg, exp_avg_sq}, extra);

    auto arg_p = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(param), get_ov_shape(param));
    auto arg_g = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad), get_ov_shape(grad));
    auto arg_m = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(exp_avg), get_ov_shape(exp_avg));
    auto arg_v = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(exp_avg_sq), get_ov_shape(exp_avg_sq));

    auto elem_type = arg_p->get_element_type();
    auto arg_inv_bc1 = std::make_shared<ov::opset1::Parameter>(elem_type, ov::Shape{});
    auto arg_inv_bc2 = std::make_shared<ov::opset1::Parameter>(elem_type, ov::Shape{});
    auto arg_lr = std::make_shared<ov::opset1::Parameter>(elem_type, ov::Shape{});
    auto arg_factor = std::make_shared<ov::opset1::Parameter>(elem_type, ov::Shape{});

    // Coupled weight decay (Adam) folds weight_decay * param into effective_grad;
    // decoupled weight decay (AdamW) keeps pure gradient and decays param directly below.
    std::shared_ptr<ov::Node> effective_grad = arg_g;
    if (!decoupled_weight_decay && weight_decay != 0.0) {
        auto wd_c = ov::opset1::Constant::create(elem_type, ov::Shape{}, {static_cast<float>(weight_decay)});
        effective_grad = std::make_shared<ov::opset1::Add>(arg_g, std::make_shared<ov::opset1::Multiply>(wd_c, arg_p));
    }

    // m_t = beta1 * m_{t-1} + (1 - beta1) * g
    auto b1_c = ov::opset1::Constant::create(elem_type, ov::Shape{}, {static_cast<float>(beta1)});
    auto b1_inv = ov::opset1::Constant::create(elem_type, ov::Shape{}, {static_cast<float>(1.0 - beta1)});
    auto new_m = std::make_shared<ov::opset1::Add>(
        std::make_shared<ov::opset1::Multiply>(b1_c, arg_m),
        std::make_shared<ov::opset1::Multiply>(b1_inv, effective_grad)
    );

    // v_t = beta2 * v_{t-1} + (1 - beta2) * g^2
    auto b2_c = ov::opset1::Constant::create(elem_type, ov::Shape{}, {static_cast<float>(beta2)});
    auto b2_inv = ov::opset1::Constant::create(elem_type, ov::Shape{}, {static_cast<float>(1.0 - beta2)});
    auto g_sq = std::make_shared<ov::opset1::Multiply>(effective_grad, effective_grad);
    auto new_v = std::make_shared<ov::opset1::Add>(
        std::make_shared<ov::opset1::Multiply>(b2_c, arg_v),
        std::make_shared<ov::opset1::Multiply>(b2_inv, g_sq)
    );

    // Bias corrections (passed dynamically via 0-D scalar inputs)
    auto m_hat = std::make_shared<ov::opset1::Multiply>(new_m, arg_inv_bc1);
    auto v_hat = std::make_shared<ov::opset1::Multiply>(new_v, arg_inv_bc2);

    // p_t = p_{t-1} - lr * (m_hat / (sqrt(v_hat) + eps))
    auto eps_c = ov::opset1::Constant::create(elem_type, ov::Shape{}, {static_cast<float>(eps)});
    auto sqrt_v = std::make_shared<ov::opset1::Sqrt>(v_hat);
    auto denom = std::make_shared<ov::opset1::Add>(sqrt_v, eps_c);
    auto step_val = std::make_shared<ov::opset1::Divide>(m_hat, denom);

    auto update = std::make_shared<ov::opset1::Multiply>(arg_lr, step_val);

    std::shared_ptr<ov::Node> base_p = arg_p;
    ov::ParameterVector params = {arg_p, arg_g, arg_m, arg_v, arg_inv_bc1, arg_inv_bc2, arg_lr};

    double inv_bc1 = 1.0 / (1.0 - std::pow(beta1, step));
    double inv_bc2 = 1.0 / (1.0 - std::pow(beta2, step));
    auto scalar_opts = param.options().device(torch::kCPU);
    auto inv_bc1_t = torch::full({}, inv_bc1, scalar_opts);
    auto inv_bc2_t = torch::full({}, inv_bc2, scalar_opts);
    auto lr_t = torch::full({}, lr, scalar_opts);
    std::vector<torch::Tensor> inputs = {param, grad, exp_avg, exp_avg_sq, inv_bc1_t, inv_bc2_t, lr_t};

    if (decoupled_weight_decay && weight_decay != 0.0) {
        base_p = std::make_shared<ov::opset1::Multiply>(arg_p, arg_factor);
        params.push_back(arg_factor);
        inputs.push_back(torch::full({}, 1.0 - lr * weight_decay, scalar_opts));
    }
    auto new_p = std::make_shared<ov::opset1::Subtract>(base_p, update);

    auto model = std::make_shared<ov::Model>(
        ov::OutputVector{new_p, new_m, new_v},
        params
    );

    // Execute single fused multi-output optimizer step on Level Zero NPU
    return execute_multi_output_op(key, model, inputs);
}

std::vector<torch::Tensor> npu_adam_step(torch::Tensor param, torch::Tensor grad,
                                         torch::Tensor exp_avg, torch::Tensor exp_avg_sq,
                                         double lr, double beta1, double beta2, double eps,
                                         double weight_decay, int64_t step) {
    return npu_adam_step_impl(param, grad, exp_avg, exp_avg_sq, lr, beta1, beta2, eps, weight_decay, step, false);
}

std::vector<torch::Tensor> npu_adamw_step(torch::Tensor param, torch::Tensor grad,
                                          torch::Tensor exp_avg, torch::Tensor exp_avg_sq,
                                          double lr, double beta1, double beta2, double eps,
                                          double weight_decay, int64_t step) {
    return npu_adam_step_impl(param, grad, exp_avg, exp_avg_sq, lr, beta1, beta2, eps, weight_decay, step, true);
}

std::vector<torch::Tensor> npu_sgd_step(torch::Tensor param, torch::Tensor grad,
                                        torch::Tensor momentum_buffer, double lr,
                                        double momentum, double weight_decay,
                                        double dampening, bool nesterov, bool has_momentum_buffer) {
    // Omit lr from cache key and pass it as a 0-D scalar Parameter so lr schedulers never recompile.
    std::string extra;
    extra.reserve(64);
    extra += format_double(momentum);
    extra += "_";
    extra += format_double(weight_decay);
    extra += "_";
    extra += format_double(dampening);
    extra += "_";
    extra += nesterov ? "1" : "0";
    extra += "_";
    extra += has_momentum_buffer ? "1" : "0";

    auto elem_type = torch_dtype_to_ov(param);
    auto p_shape = get_ov_shape(param);
    auto g_shape = get_ov_shape(grad);

    auto arg_p = std::make_shared<ov::opset1::Parameter>(elem_type, p_shape);
    auto arg_g = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(grad), g_shape);
    auto arg_lr = std::make_shared<ov::opset1::Parameter>(elem_type, ov::Shape{});
    auto lr_t = torch::full({}, lr, param.options().device(torch::kCPU));

    std::shared_ptr<ov::Node> effective_grad = arg_g;
    if (weight_decay != 0.0) {
        auto wd_c = ov::opset1::Constant::create(elem_type, ov::Shape{}, {static_cast<float>(weight_decay)});
        auto decay = std::make_shared<ov::opset1::Multiply>(arg_p, wd_c);
        effective_grad = std::make_shared<ov::opset1::Add>(arg_g, decay);
    }

    if (momentum != 0.0) {
        std::shared_ptr<ov::Node> new_buf;
        ov::ParameterVector params = {arg_p, arg_g, arg_lr};
        std::vector<torch::Tensor> inputs = {param, grad, lr_t};

        if (!has_momentum_buffer) {
            new_buf = effective_grad;
        } else {
            auto buf_shape = get_ov_shape(momentum_buffer);
            auto arg_buf = std::make_shared<ov::opset1::Parameter>(torch_dtype_to_ov(momentum_buffer), buf_shape);
            params.push_back(arg_buf);
            inputs.push_back(momentum_buffer);

            auto mom_c = ov::opset1::Constant::create(elem_type, ov::Shape{}, {static_cast<float>(momentum)});
            auto damp_c = ov::opset1::Constant::create(elem_type, ov::Shape{}, {static_cast<float>(1.0 - dampening)});

            auto term1 = std::make_shared<ov::opset1::Multiply>(arg_buf, mom_c);
            auto term2 = std::make_shared<ov::opset1::Multiply>(effective_grad, damp_c);
            new_buf = std::make_shared<ov::opset1::Add>(term1, term2);
        }

        std::shared_ptr<ov::Node> update_dir;
        if (nesterov) {
            auto mom_c = ov::opset1::Constant::create(elem_type, ov::Shape{}, {static_cast<float>(momentum)});
            auto nest_term = std::make_shared<ov::opset1::Multiply>(new_buf, mom_c);
            update_dir = std::make_shared<ov::opset1::Add>(effective_grad, nest_term);
        } else {
            update_dir = new_buf;
        }

        auto step_val = std::make_shared<ov::opset1::Multiply>(update_dir, arg_lr);
        auto new_p = std::make_shared<ov::opset1::Subtract>(arg_p, step_val);

        std::string key = has_momentum_buffer
                              ? get_key("sgd_step", {param, grad, momentum_buffer}, extra)
                              : get_key("sgd_step", {param, grad}, extra);
        auto model = std::make_shared<ov::Model>(
            ov::OutputVector{new_p, new_buf},
            params
        );
        return execute_multi_output_op(key, model, inputs);
    } else {
        auto step_val = std::make_shared<ov::opset1::Multiply>(effective_grad, arg_lr);
        auto new_p = std::make_shared<ov::opset1::Subtract>(arg_p, step_val);

        std::string key = has_momentum_buffer
                              ? get_key("sgd_step", {param, grad, momentum_buffer}, extra)
                              : get_key("sgd_step", {param, grad}, extra);
        auto model = std::make_shared<ov::Model>(
            ov::OutputVector{new_p},
            ov::ParameterVector{arg_p, arg_g, arg_lr}
        );
        auto out_p = execute_op(key, model, {param, grad, lr_t});
        return {out_p, momentum_buffer};
    }
}
