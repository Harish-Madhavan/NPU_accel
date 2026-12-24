#include "include/ops_common.h"

#include <cstring>
#include <unordered_map>

#include "include/ops.h"

ov::element::Type torch_dtype_to_ov(const torch::Tensor& t) {
    static const std::unordered_map<c10::ScalarType, ov::element::Type> map = {
        {torch::kFloat, ov::element::f32}, {torch::kHalf, ov::element::f16},
        {torch::kBFloat16, ov::element::bf16}, {torch::kDouble, ov::element::f64},
        {torch::kInt, ov::element::i32}, {torch::kLong, ov::element::i64},
        {torch::kShort, ov::element::i16}, {torch::kChar, ov::element::i8},
        {torch::kByte, ov::element::u8}, {torch::kBool, ov::element::boolean}
    };
    auto it = map.find(t.scalar_type());
    if (it != map.end()) return it->second;
    TORCH_CHECK(false, "[Intel NPU] Unsupported torch dtype: ", t.scalar_type());
}

torch::Dtype ov_dtype_to_torch(ov::element::Type ov_type) {
    static const std::unordered_map<ov::element::Type_t, torch::Dtype> map = {
        {ov::element::f32, torch::kFloat}, {ov::element::f16, torch::kHalf},
        {ov::element::bf16, torch::kBFloat16}, {ov::element::f64, torch::kDouble},
        {ov::element::i32, torch::kInt}, {ov::element::i64, torch::kLong},
        {ov::element::i16, torch::kShort}, {ov::element::i8, torch::kChar},
        {ov::element::u8, torch::kByte}, {ov::element::boolean, torch::kBool}
    };
    auto it = map.find(ov_type);
    if (it != map.end()) return it->second;
    TORCH_CHECK(false, "[Intel NPU] Unsupported OpenVINO dtype: ", ov_type.get_type_name());
}

torch::Tensor ensure_contiguous(const torch::Tensor& t) {
    return t.is_contiguous() ? t : t.contiguous();
}

ov::Shape get_ov_shape(const torch::Tensor& t) {
    ov::Shape shape;
    for (auto d : t.sizes()) shape.push_back(d);
    return shape;
}

std::string format_int_list(const std::string& prefix, const std::vector<int64_t>& vec) {
    std::string s;
    s.reserve(prefix.size() + vec.size() * 8);
    s += prefix;
    for (auto v : vec) {
        s += std::to_string(v);
        s += ',';
    }
    return s;
}

std::string format_double(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string get_shape_str(const torch::Tensor& t) {
    std::string s;
    s.reserve(t.dim() * 8);
    for (auto d : t.sizes()) {
        s += std::to_string(d);
        s += 'x';
    }
    return s;
}

std::string get_key(const std::string& op_name, const std::vector<torch::Tensor>& inputs,
                    const std::string& extra_args) {
    std::string key;
    key.reserve(op_name.size() + inputs.size() * 24 + extra_args.size() + 8);
    key += op_name;
    key += '_';
    for (const auto& t : inputs) {
        if (!t.defined()) {
            key += "undef_";
            continue;
        }
        for (auto s : t.sizes()) {
            key += std::to_string(s);
            key += 'x';
        }
        key += c10::toString(t.scalar_type());
        key += '_';
    }
    key += extra_args;
    return key;
}

std::shared_ptr<ov::Node> i64_const(const std::vector<int64_t>& vals) {
    return ov::opset1::Constant::create(ov::element::i64, ov::Shape{vals.size()}, vals);
}

std::shared_ptr<ov::Node> i64_scalar(int64_t v) {
    return ov::opset1::Constant::create(ov::element::i64, ov::Shape{},
                                        std::vector<int64_t>{v});
}

torch::Tensor mul_scalar(const torch::Tensor& t, double value) {
    auto scalar = torch::full({}, value, t.options());
    return npu_mul(t, scalar);
}

std::vector<torch::Tensor> execute_multi_output_op_with_full_key(
    const std::string& key,
    const std::string& full_key,
    std::shared_ptr<ov::Model> model,
    const std::vector<torch::Tensor>& inputs) {
    try {
        auto& backend = NPUBackend::getInstance();
        backend.getOrCompileModel(full_key, model);
        auto infer_request = backend.getOrCachedInferRequest(full_key);

        std::vector<torch::Tensor> contiguous_inputs;
        contiguous_inputs.reserve(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            contiguous_inputs.push_back(ensure_contiguous(inputs[i]));
        }

        for (size_t i = 0; i < contiguous_inputs.size(); ++i) {
            const auto& t = contiguous_inputs[i];
            TORCH_CHECK(t.device().is_cpu(),
                        "[Intel NPU] Expected CPU tensor for NPU execution at input ", i,
                        ", got ", t.device());
            ov::element::Type ov_type = torch_dtype_to_ov(t);
            ov::Shape shape(t.sizes().begin(), t.sizes().end());

            ov::Tensor input_tensor(ov_type, shape, t.numel() > 0 ? t.data_ptr() : nullptr);
            infer_request.set_input_tensor(i, input_tensor);
        }

        auto compiled_model = infer_request.get_compiled_model();
        size_t num_outputs = compiled_model.outputs().size();
        std::vector<torch::Tensor> results(num_outputs);
        std::vector<bool> preallocated(num_outputs, false);

        for (size_t i = 0; i < num_outputs; ++i) {
            auto out_port = compiled_model.output(i);
            auto partial_shape = out_port.get_partial_shape();
            if (partial_shape.is_static()) {
                auto output_shape = partial_shape.get_shape();
                auto output_ov_type = out_port.get_element_type();
                std::vector<int64_t> torch_shape(output_shape.begin(), output_shape.end());
                torch::Dtype torch_out_dtype = ov_dtype_to_torch(output_ov_type);
                results[i] = torch::empty(torch_shape, torch::TensorOptions().dtype(torch_out_dtype).device(torch::kCPU));
                ov::Tensor output_tensor(output_ov_type, output_shape, results[i].data_ptr());
                infer_request.set_output_tensor(i, output_tensor);
                preallocated[i] = true;
            }
        }

        infer_request.infer();

        for (size_t i = 0; i < num_outputs; ++i) {
            if (!preallocated[i]) {
                auto output_tensor = infer_request.get_output_tensor(i);
                auto output_shape = output_tensor.get_shape();
                auto output_ov_type = output_tensor.get_element_type();

                std::vector<int64_t> torch_shape(output_shape.begin(), output_shape.end());
                torch::Dtype torch_out_dtype = ov_dtype_to_torch(output_ov_type);

                results[i] = torch::empty(torch_shape, torch::TensorOptions().dtype(torch_out_dtype).device(torch::kCPU));
                TORCH_CHECK(results[i].nbytes() == output_tensor.get_byte_size(),
                            "[Intel NPU] OpenVINO output size does not match the allocated PyTorch tensor.");
                std::memcpy(results[i].data_ptr(), output_tensor.data(), output_tensor.get_byte_size());
            }
        }

        return results;

    } catch (const std::exception& e) {
        TORCH_CHECK(false,
                    "[Intel NPU] Multi-output execution failed for key '" + key + "': " + std::string(e.what()));
    }
    return {};
}

std::vector<torch::Tensor> execute_multi_output_op(const std::string& key,
                                                   std::shared_ptr<ov::Model> model,
                                                   const std::vector<torch::Tensor>& inputs) {
    auto& backend = NPUBackend::getInstance();
    const std::string full_key = key + "_" + backend.getCompileConfigKey();
    return execute_multi_output_op_with_full_key(key, full_key, std::move(model), inputs);
}

torch::Tensor execute_op(const std::string& key, std::shared_ptr<ov::Model> model,
                         const std::vector<torch::Tensor>& inputs) {
    auto results = execute_multi_output_op(key, std::move(model), inputs);
    TORCH_CHECK(!results.empty(), "[Intel NPU] Execution produced no outputs for key '", key, "'");
    return std::move(results[0]);
}
