#include <ATen/ATen.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <initializer_list>
#include <vector>

template <bool Backward>
__global__ void square_kernel(const double* input, const double* gradient, double* result, int64_t count) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        result[i] = Backward ? (2.0 * input[i]) * gradient[i] : input[i] * input[i];
    }
}

at::Tensor square_cuda(const at::Tensor& input, const at::Tensor& gradient) {
    const c10::cuda::CUDAGuard guard(input.device());
    auto output = at::empty_like(input);
    const int64_t count = input.numel();
    if (count == 0) return output;
    const int threads = 128;
    const int blocks = static_cast<int>(std::min<int64_t>((count - 1) / threads + 1, 4096));
    const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
    const double* src = input.const_data_ptr<double>();
    double* dst = output.mutable_data_ptr<double>();
    if (gradient.defined()) {
        square_kernel<true><<<blocks, threads, 0, stream>>>(src, gradient.const_data_ptr<double>(), dst, count);
    } else {
        square_kernel<false><<<blocks, threads, 0, stream>>>(src, nullptr, dst, count);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

namespace {
constexpr int stores = 6;
constexpr int parameters = 15;
constexpr int processes = 7;
constexpr int forcing_fields = 4;
constexpr int pbm_trace = 26;
constexpr int g1_trace = 29;
constexpr int candidate_trace = 43;

__device__ double min_flux(double a, double b) {
    /* 与 torch.minimum 一致，不吞掉 NaN. */
    return isnan(a) ? a : (isnan(b) || b < a ? b : a);
}

__device__ double floor_zero(double v) {
    return v < 0.0 ? 0.0 : v;
}

__device__ double ceiling_one(double v) {
    return v > 1.0 ? 1.0 : v;
}

__device__ double unit_interval(double v) {
    return ceiling_one(floor_zero(v));
}

__device__ double equal_zero(double v) {
    return v == 0.0 ? 1.0 : 0.0;
}

__device__ double pow_flux(double a, double b) { return pow(a, b); }
__device__ double absolute_flux(double x) { return fabs(x); }

__device__ double neural(double available, double local, double logit, double a, double b) {
    return available * (1.0 / (1.0 + exp(-(logit + a * log1p(available) + b * log1p(local)))));
}

__device__ double lerp_flux(double a, double b, double w) {
    return fabs(w) < 0.5 ? a + w * (b - a) : b - (b - a) * (1.0 - w);
}

struct DailyTape;

struct Variable {
    double value;
    DailyTape* tape;
    int index;

    __device__ Variable(double v = 0.0, DailyTape* owner = nullptr, int i = -1)
        : value(v), tape(owner), index(i) {}
};

/* 单日算子最多使用 256 个节点. 每一日重建并反扫同一磁带,
   避免跨天复制全部中间量. 水库 VJP 顺时间倒序接力. */
struct DailyTape {
    static constexpr int limit = 256;
    struct Node { double da, db; short a, b; };
    Node nodes[limit];
    double adjoint[limit];
    int used;

    __device__ Variable push(double v, int a, double da, int b, double db) {
        if (used >= limit) asm volatile("trap;");
        const int i = used++;
        nodes[i] = {da,db,static_cast<short>(a),static_cast<short>(b)};
        adjoint[i] = 0.0;
        return Variable(v,this,i);
    }

    __device__ Variable input(double v) { return push(v,-1,0.0,-1,0.0); }

    __device__ void seed(Variable v, double g) {
        if (v.index >= 0) adjoint[v.index] += g;
    }

    __device__ double value(Variable v) const { return v.index < 0 ? 0.0 : adjoint[v.index]; }

    __device__ void reverse() {
        for (int i = used - 1; i >= 0; --i) {
            const double g = adjoint[i];
            /* 不让未激活分支的 0 与奇异局部导数相乘. */
            if (g == 0.0) continue;
            const Node node = nodes[i];
            if (node.a >= 0 && node.da != 0.0) adjoint[node.a] += g * node.da;
            if (node.b >= 0 && node.db != 0.0) adjoint[node.b] += g * node.db;
        }
    }
};

__device__ Variable derivative(double value, Variable a, double da, Variable b, double db) {
    DailyTape* tape = a.tape ? a.tape : b.tape;
    return tape ? tape->push(value,a.index,da,b.index,db) : Variable(value);
}

__device__ Variable operator+(Variable a, Variable b) {
    return derivative(a.value + b.value,a,1.0,b,1.0);
}

__device__ Variable operator-(Variable a, Variable b) {
    return derivative(a.value - b.value,a,1.0,b,-1.0);
}

__device__ Variable operator*(Variable a, Variable b) {
    return derivative(a.value * b.value,a,b.value,b,a.value);
}

__device__ Variable operator/(Variable a, Variable b) {
    const double value = a.value / b.value;
    return derivative(value,a,1.0 / b.value,b,-value / b.value);
}

__device__ Variable min_flux(Variable a, Variable b) {
    if (isnan(a.value) || a.value < b.value) return a;
    if (isnan(b.value) || b.value < a.value) return b;
    return derivative(a.value,a,0.5,b,0.5);
}

__device__ Variable floor_zero(Variable v) { return v.value < 0.0 ? Variable(0.0) : v; }
__device__ Variable ceiling_one(Variable v) { return v.value > 1.0 ? Variable(1.0) : v; }
__device__ Variable unit_interval(Variable v) { return ceiling_one(floor_zero(v)); }
__device__ Variable equal_zero(Variable v) { return Variable(v.value == 0.0 ? 1.0 : 0.0); }

__device__ Variable pow_flux(Variable a, Variable b) {
    const double value = pow_flux(a.value,b.value);
    const double dbase = b.value == 0.0 ? 0.0 : b.value * pow(a.value,b.value - 1.0);
    /* PyTorch 对合法正指数和零底数的指数梯度为 0. */
    const double dexponent = a.value == 0.0 && b.value >= 0.0 ? 0.0 : value * log(a.value);
    return derivative(value,a,dbase,b,dexponent);
}

__device__ Variable logarithm_one_plus(Variable a) {
    return derivative(log1p(a.value),a,1.0 / (1.0 + a.value),Variable(),0.0);
}

__device__ Variable neural(Variable available, Variable local, Variable logit, Variable a, Variable b) {
    const Variable z = logit + a * logarithm_one_plus(available) + b * logarithm_one_plus(local);
    const double scale = 1.0 / (1.0 + exp(-z.value));
    const Variable sigmoid = derivative(scale,z,scale * (1.0 - scale),Variable(),0.0);
    return available * sigmoid;
}

__device__ Variable lerp_flux(Variable a, Variable b, Variable w) {
    const double value = lerp_flux(a.value,b.value,w.value);
    const Variable ends = derivative(value,a,1.0 - w.value,b,w.value);
    return derivative(value,ends,1.0,w,b.value - a.value);
}

template <typename S>
__device__ S sum_stores(const S* values) {
    S total = 0.0;
#pragma unroll
    for (int i = 0; i < stores; ++i) total = total + values[i];
    return total;
}

template <int Kind, int Diag, typename S>
struct Route {
    const S* context;
    const S* weights;
    const S* gates;
    S* diagnostic;

    __device__ S operator()(int i, S physical, S available, S local) const {
        if constexpr (Kind == 0) {
            return physical;
        } else {
            const S candidate = neural(available, local, context[i], weights[2*i], weights[2*i+1]);
            if constexpr (Kind == 1) {
                return candidate;
            } else {
                if constexpr (Diag != 0) {
                    diagnostic[15+i] = gates[i];
                    diagnostic[22+i] = absolute_flux(candidate - physical);
                }
                if constexpr (Diag == 2) {
                    diagnostic[29+2*i] = physical;
                    diagnostic[30+2*i] = candidate;
                }
                return lerp_flux(physical, candidate, gates[i]);
            }
        }
    }
};

/* Kind 依次为 C77、C70、HydroMoE-G1. C77/C70 对应 bounded_day_step;
   G1 对应 bounded_hydro_step 以及论文诊断列排序. */
template <int Kind, int Diag, typename S>
__device__ S day_step(
    const S* weather, const S* p, S cover, S* s, const S* context,
    const S* weights, const S* gates, S* diag) {
    constexpr bool physical = Kind != 1;
    const Route<Kind, Diag, S> route{context, weights, gates, diag};
    S original_total = 0.0;
    if constexpr (Diag != 0) original_total = sum_stores(s);

    const S precipitation = weather[0], temperature = weather[1], pet = weather[2];
    const S snow_input = precipitation * unit_interval((p[9] - temperature) / p[10]);
    const S rain = precipitation - snow_input;
    const S snow_available = s[0] + snow_input;
    const S melt = min_flux(floor_zero(temperature) * (weather[3] * p[11] + p[12]), snow_available);
    s[0] = snow_available - melt;

    const S canopy_capacity = p[13] * cover;
    const S interception = rain * cover;
    const S intercepted = s[1] + interception;
    const S wetness = ceiling_one(intercepted / (canopy_capacity + equal_zero(canopy_capacity)));
    const S canopy_et = min_flux((pet * cover) * wetness, intercepted);
    s[1] = min_flux(canopy_capacity, intercepted - canopy_et);
    const S throughfall = intercepted - canopy_et - s[1];
    const S liquid = rain - interception + throughfall + melt;

    S direct;
    if constexpr (physical) {
        const S physical_direct = min_flux(liquid * pow_flux(s[2] / p[0], p[7]), liquid);
        direct = route(0, physical_direct, liquid, s[2]);
    } else {
        /* AST 只改原三元表达式的物理分支. 神经分支保留零水位导数. */
        direct = route(0, S(0.0), liquid, s[2]);
    }
    const S potential_infiltration = liquid - direct;
    const S infiltration = min_flux(potential_infiltration, floor_zero(p[0] - s[2]));
    const S overflow = potential_infiltration - infiltration;
    s[2] = s[2] + infiltration;
    const S recharge = route(2, physical ? s[2] * p[2] : S(0.0), s[2], infiltration);
    s[2] = s[2] - recharge;
    const S pet_soil = pet - canopy_et;
    S physical_et = 0.0;
    if constexpr (physical) {
        const S wilt = p[0] * p[1];
        const S stress = unit_interval((s[2] - wilt) / ((p[0] - wilt) * p[14]));
        physical_et = min_flux(s[2], (pet_soil * p[8]) * stress);
    }
    S et_available = 0.0;
    if constexpr (Kind != 0) et_available = min_flux(s[2], pet_soil * S(1.8));
    const S soil_et = route(1, physical_et, et_available, s[2]);
    s[2] = s[2] - soil_et;

    const S surface_generation = direct + overflow;
    const S surface_available = s[3] + surface_generation;
    const S q_surface = route(3, physical ? surface_available * (S(1.0) / (S(1.0) + p[3])) : S(0.0),
                              surface_available, s[3]);
    s[3] = surface_available - q_surface;
    const S upper_available = s[4] + recharge;
    const S q_inter = route(4, physical ? upper_available / (S(1.0) + p[4]) : S(0.0), upper_available, s[4]);
    const S remaining = upper_available - q_inter;
    const S deep = route(5, physical ? min_flux(upper_available * p[5], remaining) : S(0.0),
                         remaining, upper_available);
    s[4] = remaining - deep;
    const S lower_available = s[5] + deep;
    const S q_base = route(6, physical ? lower_available * (S(1.0) / (S(1.0) + p[6])) : S(0.0),
                          lower_available, s[5]);
    s[5] = lower_available - q_base;
    const S q = q_surface + q_inter + q_base;

    if constexpr (Diag != 0 && Kind == 2) {
        diag[0] = direct;
        diag[1] = soil_et;
        diag[2] = recharge;
        diag[3] = q_surface;
        diag[4] = q_inter;
        diag[5] = deep;
        diag[6] = q_base;
#pragma unroll
        for (int i = 0; i < stores; ++i) diag[i+7] = s[i];
        diag[13] = canopy_et + soil_et;
        diag[14] = sum_stores(s) - original_total;
    } else if constexpr (Diag != 0) {
#pragma unroll
        for (int i = 0; i < stores; ++i) diag[i] = s[i];
        const S total = sum_stores(s);
        const S et = canopy_et + soil_et;
        const S external = lower_available * S(0.0);
        diag[6] = total;
        diag[7] = snow_input;
        diag[8] = rain;
        diag[9] = melt;
        diag[10] = interception;
        diag[11] = throughfall;
        diag[12] = canopy_et;
        diag[13] = soil_et;
        diag[14] = et;
        diag[15] = surface_generation;
        diag[16] = overflow;
        diag[17] = infiltration;
        diag[18] = recharge;
        diag[19] = q_surface;
        diag[20] = q_inter;
        diag[21] = deep;
        diag[22] = q_base;
        diag[23] = q;
        diag[24] = external;
        diag[25] = precipitation - q - et - external - (total - original_total);
    }
    return q;
}

template <int Width>
__device__ void load_daily(
    const double* tensor, int64_t basin, int64_t day, int64_t n, int64_t days, bool soa, double* out) {
#pragma unroll
    for (int c = 0; c < Width; ++c)
        out[c] = tensor[soa ? (day*Width+c)*n+basin : (basin*days+day)*Width+c];
}

template <int Kind, int Diag>
__global__ void forward_scan(
    const double* forcing, const double* theta, const double* cover, const double* initial,
    const double* context, const double* weights, const double* gates, int64_t n, int64_t days, bool soa,
    double* q, double* final, double* trace, double* trajectory) {
    const int64_t basin = static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (basin >= n) return;
    double s[stores], p[parameters], w[2*processes];
#pragma unroll
    for (int i = 0; i < stores; ++i) s[i] = initial[basin*stores+i];
#pragma unroll
    for (int i = 0; i < parameters; ++i) p[i] = theta[basin*parameters+i];
    if constexpr (Kind != 0) {
#pragma unroll
        for (int i = 0; i < 2*processes; ++i) w[i] = weights[i];
    }
    const double fraction = cover[basin];
    for (int64_t day = 0; day < days; ++day) {
        constexpr int width = Kind != 2 ? pbm_trace : (Diag == 2 ? candidate_trace : g1_trace);
        const int64_t row = basin*days+day;
        double met[forcing_fields], c[processes], g[processes];
        load_daily<forcing_fields>(forcing,basin,day,n,days,soa,met);
        if constexpr (Kind != 0) load_daily<processes>(context,basin,day,n,days,soa,c);
        if constexpr (Kind == 2) load_daily<processes>(gates,basin,day,n,days,soa,g);
        if (trajectory != nullptr) {
#pragma unroll
            for (int i = 0; i < stores; ++i) trajectory[row*stores+i] = s[i];
        }
        q[row] = day_step<Kind,Diag>(met,p,fraction,s,c,w,g,Diag ? trace+row*width : nullptr);
    }
#pragma unroll
    for (int i = 0; i < stores; ++i) final[basin*stores+i] = s[i];
}

template <int Kind, int Diag>
void launch_forward(
    const at::Tensor& f, const at::Tensor& p, const at::Tensor& cover, const at::Tensor& initial,
    const at::Tensor& c, const at::Tensor& w, const at::Tensor& g, int64_t n, int64_t days,
    int threads, bool soa, const c10::cuda::CUDAStream& stream,
    at::Tensor& q, at::Tensor& final, at::Tensor& tr, at::Tensor& trajectory) {
    const auto blocks = static_cast<unsigned int>((n-1)/threads+1);
    forward_scan<Kind,Diag><<<blocks,threads,0,stream>>>(
        f.const_data_ptr<double>(),p.const_data_ptr<double>(),cover.const_data_ptr<double>(),
        initial.const_data_ptr<double>(),c.const_data_ptr<double>(),w.const_data_ptr<double>(),
        g.const_data_ptr<double>(),n,days,soa,q.mutable_data_ptr<double>(),final.mutable_data_ptr<double>(),
        Diag ? tr.mutable_data_ptr<double>() : nullptr,
        trajectory.numel() ? trajectory.mutable_data_ptr<double>() : nullptr);
}

at::Tensor daily_layout(const at::Tensor& input, bool soa) {
    return soa && input.dim() == 3 ? input.permute({1,2,0}).contiguous() : input;
}

void record_inputs(std::initializer_list<at::Tensor> tensors, const c10::cuda::CUDAStream& stream) {
    /* 与输入当前 stream 一致, 保留跨 stream 输入的 allocator 存储生命周期. */
    for (const auto& tensor : tensors) {
        if (tensor.numel() != 0) c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(),stream);
    }
}

template <int Kind>
__global__ void backward_scan(
    const double* forcing, const double* theta, const double* cover, const double* context,
    const double* weights, const double* gates, const double* trajectory,
    const double* dq, const double* dfinal, int64_t n, int64_t days, bool soa, bool daily_weights,
    double* dforcing, double* dtheta, double* dcover, double* dinitial,
    double* dcontext, double* dweights_partial, double* dgates) {
    const int64_t basin = static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (basin >= n) return;
    double state_vjp[stores], total_theta[parameters]{}, total_weights[2*processes]{};
    double total_cover = 0.0;
#pragma unroll
    for (int i = 0; i < stores; ++i) state_vjp[i] = dfinal[basin*stores+i];
    for (int64_t day = days; day-- > 0;) {
        DailyTape tape;
        tape.used = 0;
        const int64_t row = basin*days+day;
        double met[forcing_fields], daily_context[processes], daily_gates[processes];
        load_daily<forcing_fields>(forcing,basin,day,n,days,soa,met);
        Variable f[forcing_fields], p[parameters], s0[stores], s[stores];
        Variable c[processes], w[2*processes], g[processes];
#pragma unroll
        for (int i = 0; i < forcing_fields; ++i) f[i] = tape.input(met[i]);
#pragma unroll
        for (int i = 0; i < parameters; ++i) p[i] = tape.input(theta[basin*parameters+i]);
#pragma unroll
        for (int i = 0; i < stores; ++i) s[i] = s0[i] = tape.input(trajectory[row*stores+i]);
        const Variable fraction = tape.input(cover[basin]);
        if constexpr (Kind != 0) {
            load_daily<processes>(context,basin,day,n,days,soa,daily_context);
#pragma unroll
            for (int i = 0; i < processes; ++i) c[i] = tape.input(daily_context[i]);
#pragma unroll
            for (int i = 0; i < 2*processes; ++i)
                w[i] = tape.input(weights[(Kind == 1 && daily_weights ? day*2*processes : 0)+i]);
        }
        if constexpr (Kind == 2) {
            load_daily<processes>(gates,basin,day,n,days,soa,daily_gates);
#pragma unroll
            for (int i = 0; i < processes; ++i) g[i] = tape.input(daily_gates[i]);
        }
        const Variable q = day_step<Kind,0>(f,p,fraction,s,c,w,g,static_cast<Variable*>(nullptr));
        tape.seed(q,dq[row]);
#pragma unroll
        for (int i = 0; i < stores; ++i) tape.seed(s[i],state_vjp[i]);
        tape.reverse();
#pragma unroll
        for (int i = 0; i < stores; ++i) state_vjp[i] = tape.value(s0[i]);
#pragma unroll
        for (int i = 0; i < parameters; ++i) total_theta[i] += tape.value(p[i]);
        total_cover += tape.value(fraction);
#pragma unroll
        for (int i = 0; i < forcing_fields; ++i) dforcing[row*forcing_fields+i] = tape.value(f[i]);
        if constexpr (Kind != 0) {
#pragma unroll
            for (int i = 0; i < processes; ++i) dcontext[row*processes+i] = tape.value(c[i]);
#pragma unroll
            for (int i = 0; i < 2*processes; ++i) {
                if (Kind == 1 && daily_weights)
                    dweights_partial[(day*2*processes+i)*n+basin] = tape.value(w[i]);
                else
                    total_weights[i] += tape.value(w[i]);
            }
        }
        if constexpr (Kind == 2) {
#pragma unroll
            for (int i = 0; i < processes; ++i) dgates[row*processes+i] = tape.value(g[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < stores; ++i) dinitial[basin*stores+i] = state_vjp[i];
#pragma unroll
    for (int i = 0; i < parameters; ++i) dtheta[basin*parameters+i] = total_theta[i];
    dcover[basin] = total_cover;
    if constexpr (Kind != 0) {
#pragma unroll
        for (int i = 0; i < 2*processes; ++i)
            if (!(Kind == 1 && daily_weights)) dweights_partial[basin*2*processes+i] = total_weights[i];
    }
}

template <int Kind>
void launch_backward(
    const at::Tensor& f, const at::Tensor& p, const at::Tensor& cover,
    const at::Tensor& c, const at::Tensor& w, const at::Tensor& g, const at::Tensor& trajectory,
    const at::Tensor& dq, const at::Tensor& dfinal, int64_t n, int64_t days, int threads, bool soa,
    const c10::cuda::CUDAStream& stream, std::vector<at::Tensor>& result, at::Tensor& dweights_partial) {
    const auto blocks = static_cast<unsigned int>((n-1)/threads+1);
    backward_scan<Kind><<<blocks,threads,0,stream>>>(
        f.const_data_ptr<double>(),p.const_data_ptr<double>(),cover.const_data_ptr<double>(),
        c.const_data_ptr<double>(),w.const_data_ptr<double>(),g.const_data_ptr<double>(),
        trajectory.const_data_ptr<double>(),dq.const_data_ptr<double>(),dfinal.const_data_ptr<double>(),
        n,days,soa,w.dim() == 3,result[0].mutable_data_ptr<double>(),result[1].mutable_data_ptr<double>(),
        result[2].mutable_data_ptr<double>(),result[3].mutable_data_ptr<double>(),result[4].mutable_data_ptr<double>(),
        dweights_partial.mutable_data_ptr<double>(),result[6].mutable_data_ptr<double>());
}

template <int Kind, int Diag>
int blocks_per_sm(int threads) {
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,forward_scan<Kind,Diag>,threads,0));
    return blocks;
}

template <int Kind>
int backward_blocks_per_sm(int threads) {
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,backward_scan<Kind>,threads,0));
    return blocks;
}
}  // namespace

std::vector<at::Tensor> scan_forward_cuda(
    const at::Tensor& forcing, const at::Tensor& theta, const at::Tensor& cover, const at::Tensor& initial,
    const at::Tensor& context, const at::Tensor& weights, const at::Tensor& gates, int kind, int diag,
    int threads, int layout, bool save_trajectory) {
    const c10::cuda::CUDAGuard guard(forcing.device());
    const int64_t n = forcing.size(0), days = forcing.size(1);
    const auto stream = c10::cuda::getCurrentCUDAStream(forcing.get_device());
    const bool soa = layout == 1;
    const auto f = daily_layout(forcing,soa), c = daily_layout(context,soa), g = daily_layout(gates,soa);
    record_inputs({forcing,theta,cover,initial,context,weights,gates,f,c,g},stream);
    auto q = at::empty({n,days},forcing.options());
    auto final = at::empty({n,stores},forcing.options());
    const int width = kind != 2 ? pbm_trace : (diag == 2 ? candidate_trace : g1_trace);
    auto trace = diag ? at::empty({n,days,width},forcing.options()) : at::empty({0},forcing.options());
    auto trajectory = save_trajectory ? at::empty({n,days,stores},forcing.options()) :
                                       at::empty({0},forcing.options());
#define FORWARD(K,D) launch_forward<K,D>(f,theta,cover,initial,c,weights,g,n,days,threads,soa,stream,q,final,trace,trajectory)
    if (kind == 0) {
        if (diag) FORWARD(0,1); else FORWARD(0,0);
    } else if (kind == 1) {
        if (diag) FORWARD(1,1); else FORWARD(1,0);
    } else {
        if (diag == 2) { FORWARD(2,2); } else if (diag == 1) { FORWARD(2,1); } else { FORWARD(2,0); }
    }
#undef FORWARD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q,final,trace,trajectory};
}

std::vector<at::Tensor> scan_backward_cuda(
    const at::Tensor& forcing, const at::Tensor& theta, const at::Tensor& cover, const at::Tensor& initial,
    const at::Tensor& context, const at::Tensor& weights, const at::Tensor& gates, const at::Tensor& trajectory,
    const at::Tensor& dq, const at::Tensor& dfinal, int kind, int threads, int layout) {
    const c10::cuda::CUDAGuard guard(forcing.device());
    const int64_t n = forcing.size(0), days = forcing.size(1);
    const auto stream = c10::cuda::getCurrentCUDAStream(forcing.get_device());
    const bool soa = layout == 1;
    const auto f = daily_layout(forcing,soa), c = daily_layout(context,soa), g = daily_layout(gates,soa);
    record_inputs({forcing,theta,cover,context,weights,gates,trajectory,dq,dfinal,f,c,g},stream);
    std::vector<at::Tensor> result = {at::empty_like(forcing),at::empty_like(theta),at::empty_like(cover),
                                      at::empty_like(initial),at::empty_like(context),at::empty_like(weights),
                                      at::empty_like(gates)};
    const bool daily_weights = kind == 1 && weights.dim() == 3;
    auto partial = kind == 0 ? at::empty({0},forcing.options()) :
                   (daily_weights ? at::empty({days,2*processes,n},forcing.options()) :
                                    at::empty({n,processes,2},forcing.options()));
#define BACKWARD(K) launch_backward<K>(f,theta,cover,c,weights,g,trajectory,dq,dfinal,n,days,threads,soa,stream,result,partial)
    if (kind == 0) { BACKWARD(0); } else if (kind == 1) { BACKWARD(1); } else { BACKWARD(2); }
#undef BACKWARD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    /* 每站独立累积, 再沿站点维规约共享神经参数. 无跨流域写竞争. */
    if (daily_weights)
        result[5] = at::sum(partial,at::IntArrayRef{2}).view({days,processes,2});
    else if (kind != 0)
        result[5] = at::sum(partial,at::IntArrayRef{0});
    return result;
}

std::vector<int> scan_occupancy_cuda(const at::Tensor& example, int kind, int diag, int threads, bool backward) {
    const c10::cuda::CUDAGuard guard(example.device());
    cudaDeviceProp prop{};
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop,example.get_device()));
    int active;
    if (backward) {
        active = kind == 0 ? backward_blocks_per_sm<0>(threads) :
                 (kind == 1 ? backward_blocks_per_sm<1>(threads) : backward_blocks_per_sm<2>(threads));
    } else if (kind == 0) active = diag ? blocks_per_sm<0,1>(threads) : blocks_per_sm<0,0>(threads);
    else if (kind == 1) active = diag ? blocks_per_sm<1,1>(threads) : blocks_per_sm<1,0>(threads);
    else if (diag == 2) active = blocks_per_sm<2,2>(threads);
    else active = diag ? blocks_per_sm<2,1>(threads) : blocks_per_sm<2,0>(threads);
    return {active,prop.maxThreadsPerMultiProcessor,prop.multiProcessorCount,prop.warpSize};
}
