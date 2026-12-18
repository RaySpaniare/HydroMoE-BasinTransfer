#include <torch/extension.h>
#include <vector>

at::Tensor square_cuda(const at::Tensor& input, const at::Tensor& gradient);
std::vector<at::Tensor> scan_forward_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, int, int, int, int, bool);
std::vector<at::Tensor> scan_backward_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int, int, int);
std::vector<int> scan_occupancy_cuda(const at::Tensor&, int, int, int, bool);

at::Tensor square(const at::Tensor& input, const c10::optional<at::Tensor>& gradient) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kDouble && input.is_contiguous(),
                "input must be a contiguous CUDA FP64 tensor");
    if (gradient.has_value()) {
        TORCH_CHECK(gradient->device() == input.device() && gradient->scalar_type() == at::kDouble &&
                    gradient->is_contiguous() && gradient->sizes() == input.sizes(),
                    "gradient must match the input device, shape and dtype");
    }
    return square_cuda(input, gradient.value_or(at::Tensor()));
}

namespace {
void check_options(int kind, int diag, int block_size, int layout) {
    TORCH_CHECK(kind >= 0 && kind <= 2, "kind must be C77=0, C70=1 or HydroMoE-G1=2");
    TORCH_CHECK(diag >= 0 && diag <= (kind == 2 ? 2 : 1), "unsupported diagnostic mode");
    TORCH_CHECK(block_size == 32 || block_size == 64 || block_size == 128 || block_size == 256,
                "block size must be 32, 64, 128 or 256");
    TORCH_CHECK(layout == 0 || layout == 1, "layout must be station-major=0 or daily SoA=1");
}

void check_tensor(const at::Tensor& value, const at::Tensor& reference, const char* label) {
    TORCH_CHECK(value.is_cuda() && value.device() == reference.device() && value.scalar_type() == at::kDouble
                && value.is_contiguous(), label, " must be contiguous CUDA FP64 on the forcing device");
}

void check_inputs(
    const at::Tensor& forcing, const at::Tensor& theta, const at::Tensor& cover, const at::Tensor& initial,
    const at::Tensor& context, const at::Tensor& weights, const at::Tensor& gates, int kind, int diag, int block, int layout) {
    check_options(kind,diag,block,layout);
    check_tensor(forcing,forcing,"forcing");
    check_tensor(theta,forcing,"theta");
    check_tensor(cover,forcing,"cover");
    check_tensor(initial,forcing,"initial");
    check_tensor(context,forcing,"context");
    check_tensor(weights,forcing,"state_weights");
    check_tensor(gates,forcing,"gates");
    TORCH_CHECK(forcing.dim() == 3 && forcing.size(2) == 4 && forcing.size(0) > 0 && forcing.size(1) > 0,
                "forcing must be nonempty [B,T,4]");
    const int64_t n = forcing.size(0), days = forcing.size(1);
    TORCH_CHECK(theta.sizes() == at::IntArrayRef({n,15}), "theta must be [B,15]");
    TORCH_CHECK(cover.sizes() == at::IntArrayRef({n}), "cover must be [B]");
    TORCH_CHECK(initial.sizes() == at::IntArrayRef({n,6}), "initial must be [B,6]");
    if (kind == 0) {
        TORCH_CHECK(context.numel() == 0 && weights.numel() == 0, "C77 has no context or shared weights");
    } else {
        TORCH_CHECK(context.sizes() == at::IntArrayRef({n,days,7}), "context must be [B,T,7]");
        TORCH_CHECK(weights.sizes() == at::IntArrayRef({7,2}) ||
                    (kind == 1 && weights.sizes() == at::IntArrayRef({days,7,2})),
                    "state_weights must be [7,2], or [T,7,2] for C70 daily casts");
    }
    if (kind == 2) {
        TORCH_CHECK(gates.sizes() == at::IntArrayRef({n,days,7}), "G1 gates must be [B,T,7]");
    } else {
        TORCH_CHECK(gates.numel() == 0, "C77 and C70 have no G1 gates");
    }
}

std::vector<at::Tensor> scan_forward(
    const at::Tensor& forcing, const at::Tensor& theta, const at::Tensor& cover, const at::Tensor& initial,
    const at::Tensor& context, const at::Tensor& weights, const at::Tensor& gates, int kind, int diag,
    int block_size, int layout, bool save_trajectory) {
    check_inputs(forcing,theta,cover,initial,context,weights,gates,kind,diag,block_size,layout);
    TORCH_CHECK(weights.dim() != 3, "scan_forward expects a single shared weight tensor");
    return scan_forward_cuda(forcing,theta,cover,initial,context,weights,gates,
                             kind,diag,block_size,layout,save_trajectory);
}

std::vector<at::Tensor> scan_backward(
    const at::Tensor& forcing, const at::Tensor& theta, const at::Tensor& cover, const at::Tensor& initial,
    const at::Tensor& context, const at::Tensor& weights, const at::Tensor& gates, const at::Tensor& trajectory,
    const at::Tensor& dq, const at::Tensor& dfinal, int kind, int block_size, int layout) {
    check_inputs(forcing,theta,cover,initial,context,weights,gates,kind,0,block_size,layout);
    check_tensor(trajectory,forcing,"trajectory");
    check_tensor(dq,forcing,"dq");
    check_tensor(dfinal,forcing,"dfinal");
    const int64_t n = forcing.size(0), days = forcing.size(1);
    TORCH_CHECK(trajectory.sizes() == at::IntArrayRef({n,days,6}), "trajectory must be saved [B,T,6] pre-day states");
    TORCH_CHECK(dq.sizes() == at::IntArrayRef({n,days}), "dq must be [B,T]");
    TORCH_CHECK(dfinal.sizes() == at::IntArrayRef({n,6}), "dfinal must be [B,6]");
    return scan_backward_cuda(forcing,theta,cover,initial,context,weights,gates,trajectory,dq,dfinal,
                              kind,block_size,layout);
}

std::vector<int> scan_occupancy(const at::Tensor& input, int kind, int diag, int block_size) {
    check_options(kind,diag,block_size,0);
    TORCH_CHECK(input.is_cuda(),"occupancy requires a CUDA device example tensor");
    return scan_occupancy_cuda(input,kind,diag,block_size,false);
}

std::vector<int> scan_backward_occupancy(const at::Tensor& input, int kind, int block_size) {
    check_options(kind,0,block_size,0);
    TORCH_CHECK(input.is_cuda(),"occupancy requires a CUDA device example tensor");
    return scan_occupancy_cuda(input,kind,0,block_size,true);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("square", &square, pybind11::arg("input"), pybind11::arg("gradient") = pybind11::none());
    module.def("scan_forward",&scan_forward);
    module.def("scan_backward",&scan_backward);
    module.def("scan_occupancy",&scan_occupancy);
    module.def("scan_backward_occupancy",&scan_backward_occupancy);
}
