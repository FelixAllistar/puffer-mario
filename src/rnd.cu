// GPU Random Network Distillation (Burda et al. 2018, arXiv 1810.12894) with a separate intrinsic value head.
// Enabled via train.rnd = 1. A fixed random target g(s) = V2 ELU(V1 z(s) + c1) + c2 and a deeper trained predictor
// p(s) = U3 ELU(U2 ELU(U1 z(s) + d1) + d2) + d3 operate on running-whitened env features z(s) clipped to [-5, 5].
// Pass 1 scores every rollout state from one predictor snapshot (error e(s_{t+1}) credited to action t; transitions
// into resets get 0). Pass 2 trains the predictor on a deterministic hashed subset (rnd_keep) per Adam step.
// Intrinsic return uses a separate value head V_int(s) = w . h(s) + b on the policy trunk output h(s) so extrinsic
// values seen by the PLR archive remain untouched and checkpoints (.bin) stay unchanged.
#include <random>
#include <vector>

enum { RND_L_COUNT, RND_L_ERR, RND_L_REWARD, RND_L_STATES, RND_L_STATE_ERR, RND_L_VCOUNT, RND_L_VLOSS,
    RND_L_MAX_ERR, RND_L_MAX_RET, RND_L_GNORM, RND_L_GSTEPS, RND_L_GCLIPPED, RND_L_SLOTS };
#define RND_GBLOCKS 256
#define RND_RED 256
#define RND_ADV_THREADS 64
#define RND_SLICES 16

struct Rnd {
    int episodic, normalize, log_calls;
    int D, H, F, T, R, rows, trunk;
    float scale, lr, gamma, lambda, keep, vf_coef, grad_clip, reward_clip;
    float *gpart, *gscale;
    long nparams;
    float *params, *grads, *adam_m, *adam_v;
    int* step;
    float *X, *keepw, *ones, *count;
    float *err_all, *valid_all, *state_err_all, *ret_all;
    precision_t* rewards_int;
    float* filt;
    double* norm;
    double* log_acc;
    float* target;
    long oV1, oc1, oV2, oc2;
    long oU1, od1, oU2, od2, oU3, od3;
    float *T1, *Tout, *P1, *P2, *Pout, *err, *dPout, *dP2, *dP1;
    double *obs_mean, *obs_var, *obs_count, *obs_sum, *obs_sq;
    float *wmean, *winv, *shift, *part_s, *part_q;
    // Intrinsic value head: [w (trunk), b].
    float *vh_params, *vh_grads, *vh_m, *vh_v;
    int* vh_step;
    long mb_elems;
    precision_t *v_pred, *v_ret, *v_adv, *zero_dones;
    float* v_g;
};

__device__ __forceinline__ float rnd_elu(float z) { return z > 0.f ? z : expm1f(z); }

__global__ void rnd_bias_act(float* y, const float* b, long n, int c, int use_elu) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float z = y[i] + b[i % c];
    y[i] = use_elu ? rnd_elu(z) : z;
}

__global__ void rnd_elu_back(float* dz, const float* y, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = y[i];
    dz[i] *= v > 0.f ? 1.f : (v + 1.f);
}

__device__ __forceinline__ float rnd_valid(const precision_t* terminals, int i, int T) {
    return (i % T < T - 1 && to_float(terminals[i + 1]) == 0.f) ? 1.f : 0.f;
}

__device__ __forceinline__ bool rnd_kept(float keep, int step, long idx) {
    if (keep >= 1.f) return true;
    unsigned x = (unsigned)step * 0x9E3779B1u ^ ((unsigned)idx + 0x7F4A7C15u) ^ (unsigned)(idx >> 32) * 0x85EBCA6Bu;
    x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16;
    return (x >> 8) * (1.f / 16777216.f) < keep;
}

__device__ __forceinline__ float rnd_warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ void rnd_tree(double* sh, int K, int tid) {
    __syncthreads();
    for (int s = RND_RED / 2; s > 0; s >>= 1) {
        if (tid < s)
            for (int k = 0; k < K; k++) sh[k * RND_RED + tid] += sh[k * RND_RED + tid + s];
        __syncthreads();
    }
}

__global__ void rnd_set_shift(float* shift, const float* x, const double* mean, const double* count, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) shift[d] = *count > 0 ? (float)mean[d] : x[d];
}
__global__ void rnd_obs_partial(const float* x, const float* shift, float* part_s, float* part_q, int n, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (d >= D) return;
    int lo = (int)((long)n * y / RND_SLICES), hi = (int)((long)n * (y + 1) / RND_SLICES);
    float k = shift[d], s = 0.f, q = 0.f;
    for (int i = lo; i < hi; i++) {
        float v = x[(long)i * D + d] - k;
        s += v; q += v * v;
    }
    part_s[(long)y * D + d] = s; part_q[(long)y * D + d] = q;
}
__global__ void rnd_obs_reduce(const float* part_s, const float* part_q, double* sum, double* sq, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    double s = 0, q = 0;
    for (int y = 0; y < RND_SLICES; y++) { s += part_s[(long)y * D + d]; q += part_q[(long)y * D + d]; }
    sum[d] += s; sq[d] += q;
}
__global__ void rnd_obs_merge(double* mean, double* var, const double* count, double* sum, double* sq,
        const float* shift, float* wmean, float* winv, double n, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    double ms = sum[d] / n, vb = fmax(sq[d] / n - ms * ms, 0.0), m = shift[d] + ms;
    double c = *count, tot = c + n, delta = m - mean[d];
    mean[d] += delta * n / tot;
    var[d] = (var[d] * c + vb * n + delta * delta * c * n / tot) / tot;
    sum[d] = 0; sq[d] = 0;
    wmean[d] = (float)mean[d];
    winv[d] = (float)(1.0 / sqrt(fmax(var[d], 1e-8)));
}
__global__ void rnd_count_add(double* count, double n) { *count += n; }
__global__ void rnd_whiten(float* x, const float* wmean, const float* winv, long n, int D) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    int d = (int)(i % D);
    x[i] = fminf(fmaxf((x[i] - wmean[d]) * winv[d], -5.f), 5.f);
}

__global__ void rnd_state_err(const float* pout, const float* tout, float* err, int n, int F) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (w >= n) return;
    float sq = 0.f;
    for (int j = lane; j < F; j += 32) {
        float d = pout[(long)w * F + j] - tout[(long)w * F + j];
        sq += d * d;
    }
    sq = rnd_warp_sum(sq);
    if (lane == 0) err[w] = sq / F;
}

__global__ void rnd_credit(const precision_t* terminals, const float* err, float* err_all, float* valid_all,
        float* state_err_all, long gbase, int n, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = rnd_valid(terminals, i, T);
    state_err_all[gbase + i] = err[i];
    valid_all[gbase + i] = v;
    err_all[gbase + i] = v > 0.f ? err[i + 1] : 0.f;
}

__global__ void rnd_keep_mask(float* keepw, int n, float keep, const int* step, long gbase, float* count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float k = rnd_kept(keep, *step, gbase + i) ? 1.f : 0.f;
    keepw[i] = k;
    if (k > 0.f) atomicAdd(count, 1.f);
}

__global__ void rnd_grad(const float* pout, const float* tout, const float* keepw, const float* count, float* dpout,
        long n, int F) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    dpout[i] = keepw[i / F] / fmaxf(*count, 1.f) * 2.f / F * (pout[i] - tout[i]);
}

__global__ void rnd_filter(const float* err_all, float* filt, float* ret_all, int rows, int T, float gamma) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float f = filt[r];
    for (int t = 0; t < T; t++) {
        f = f * gamma + err_all[(long)r * T + t];
        ret_all[(long)r * T + t] = f;
    }
    filt[r] = f;
}

__global__ void rnd_norm_merge(const float* ret_all, long n, double* norm) {
    __shared__ double sh[2 * RND_RED];
    int tid = threadIdx.x;
    double s = 0, q = 0;
    for (long i = tid; i < n; i += RND_RED) {
        double v = ret_all[i];
        s += v; q += v * v;
    }
    sh[tid] = s; sh[RND_RED + tid] = q;
    rnd_tree(sh, 2, tid);
    if (tid == 0) {
        double m = sh[0] / n, vb = fmax(sh[RND_RED] / n - m * m, 0.0), c = norm[0], tot = c + n, delta = m - norm[1];
        norm[1] += delta * n / tot;
        norm[2] = (norm[2] * c + vb * n + delta * delta * c * n / tot) / tot;
        norm[0] = tot;
    }
}

__global__ void rnd_reward(precision_t* rewards_int, const float* err_all, const float* valid_all, const double* norm,
        long n, float scale, int normalize, float clip) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n || valid_all[i] <= 0.f) return;
    float r = scale * err_all[i];
    if (normalize) r = (float)(r / sqrt(fmax(norm[2], 1e-8)));
    if (clip > 0.f) r = fminf(r, clip);
    rewards_int[i + 1] = from_float(r);
}

__global__ void rnd_max_log(const float* err_all, const float* ret_all, long n, int normalize, double* log_acc) {
    __shared__ float sh[2 * RND_RED];
    int tid = threadIdx.x;
    float a = 0.f, b = 0.f;
    for (long i = tid; i < n; i += RND_RED) {
        a = fmaxf(a, err_all[i]);
        if (normalize) b = fmaxf(b, ret_all[i]);
    }
    sh[tid] = a; sh[RND_RED + tid] = b;
    __syncthreads();
    for (int s = RND_RED / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh[tid] = fmaxf(sh[tid], sh[tid + s]);
            sh[RND_RED + tid] = fmaxf(sh[RND_RED + tid], sh[RND_RED + tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        log_acc[RND_L_MAX_ERR] = fmax(log_acc[RND_L_MAX_ERR], (double)sh[0]);
        log_acc[RND_L_MAX_RET] = fmax(log_acc[RND_L_MAX_RET], (double)sh[RND_RED]);
    }
}

__global__ void rnd_epoch_log(const float* err_all, const float* valid_all, const float* state_err_all,
        const precision_t* rewards_int, long n, double* log_acc) {
    __shared__ double sh[4 * RND_RED];
    int tid = threadIdx.x;
    double a[4] = {0, 0, 0, 0};
    for (long i = tid; i < n; i += RND_RED) {
        a[0] += valid_all[i]; a[1] += err_all[i];
        a[2] += to_float(rewards_int[i]); a[3] += state_err_all[i];
    }
    for (int k = 0; k < 4; k++) sh[k * RND_RED + tid] = a[k];
    rnd_tree(sh, 4, tid);
    if (tid == 0) {
        log_acc[RND_L_COUNT] += sh[0]; log_acc[RND_L_ERR] += sh[RND_RED];
        log_acc[RND_L_REWARD] += sh[2 * RND_RED]; log_acc[RND_L_STATE_ERR] += sh[3 * RND_RED];
        log_acc[RND_L_STATES] += n;
    }
}

__global__ void rnd_vh_forward(const precision_t* h, const float* p, precision_t* v, int n, int H) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (w >= n) return;
    float s = 0.f;
    for (int j = lane; j < H; j += 32) s += to_float(h[(long)w * H + j]) * p[j];
    s = rnd_warp_sum(s);
    if (lane == 0) v[w] = from_float(s + p[H]);
}

__global__ void rnd_vh_loss(const precision_t* vp, const precision_t* ret, const precision_t* adv_int,
        precision_t* adv, float* g, int n, float vf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    g[i] = (1.f / n) * vf * (to_float(vp[i]) - to_float(ret[i]));
    adv[i] = from_float(to_float(adv[i]) + to_float(adv_int[i]));
}

__global__ void rnd_vh_reduce(const float* g, const precision_t* vp, const precision_t* ret, int n,
        float* bgrad, double* log_acc) {
    __shared__ double sh[2 * RND_RED];
    int tid = threadIdx.x;
    double s = 0, l = 0;
    for (int i = tid; i < n; i += RND_RED) {
        s += g[i];
        double d = to_float(vp[i]) - to_float(ret[i]);
        l += 0.5 * d * d;
    }
    sh[tid] = s; sh[RND_RED + tid] = l;
    rnd_tree(sh, 2, tid);
    if (tid == 0) {
        *bgrad = (float)sh[0];
        log_acc[RND_L_VLOSS] += sh[RND_RED] / fmax((double)n, 1.0);
        log_acc[RND_L_VCOUNT] += 1;
    }
}

__global__ void rnd_vh_wgrad(const float* g, const precision_t* h, float* wgrad, int n, int H) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    float s = 0.f;
    for (int i = 0; i < n; i++) s += g[i] * to_float(h[(long)i * H + j]);
    wgrad[j] = s;
}

__global__ void rnd_step_inc(int* step) { (*step)++; }

__global__ void rnd_gnorm_partial(const float* g, long n, float* part) {
    __shared__ double sh[RND_RED];
    int tid = threadIdx.x;
    double q = 0;
    for (long i = (long)blockIdx.x * RND_RED + tid; i < n; i += (long)RND_GBLOCKS * RND_RED) q += (double)g[i] * g[i];
    sh[tid] = q;
    rnd_tree(sh, 1, tid);
    if (tid == 0) part[blockIdx.x] = (float)sh[0];
}

__global__ void rnd_gnorm_scale(const float* part, float clip, float* scale, double* log_acc) {
    __shared__ double sh[RND_RED];
    int tid = threadIdx.x;
    sh[tid] = tid < RND_GBLOCKS ? part[tid] : 0.0;
    rnd_tree(sh, 1, tid);
    if (tid == 0) {
        double norm = sqrt(sh[0]);
        *scale = norm > clip ? (float)(clip / norm) : 1.f;
        log_acc[RND_L_GNORM] += norm; log_acc[RND_L_GSTEPS] += 1; log_acc[RND_L_GCLIPPED] += norm > clip;
    }
}

__global__ void rnd_adam(float* p, const float* g, float* m, float* v, long n, float lr, const int* step,
        const float* gscale) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float t = (float)*step, gi = gscale ? g[i] * *gscale : g[i];
    float mi = m[i] = b1 * m[i] + (1.f - b1) * gi;
    float vi = v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
    p[i] -= lr * (mi / (1.f - powf(b1, t))) / (sqrtf(vi / (1.f - powf(b2, t))) + eps);
}

static unsigned rnd_grid(long n) { return (unsigned)((n + BLOCK_SIZE - 1) / BLOCK_SIZE); }

static cublasComputeType_t rnd_compute = CUBLAS_COMPUTE_32F_FAST_TF32;
static void rnd_mm(cudaStream_t s, const float* A, const float* B, float* C, int M, int K, int N, float beta) {
    float alpha = 1.f;
    cublasGemmEx(cublas_handle(s), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F, N,
        A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N, rnd_compute, CUBLAS_GEMM_DEFAULT);
}
static void rnd_mm_tn(cudaStream_t s, const float* A, const float* B, float* C, int M, int K, int N, float beta) {
    float alpha = 1.f;
    cublasGemmEx(cublas_handle(s), CUBLAS_OP_N, CUBLAS_OP_T, N, K, M, &alpha, B, CUDA_R_32F, N,
        A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N, rnd_compute, CUBLAS_GEMM_DEFAULT);
}
static void rnd_mm_nt(cudaStream_t s, const float* A, const float* B, float* C, int M, int N, int K, float beta) {
    float alpha = 1.f;
    cublasGemmEx(cublas_handle(s), CUBLAS_OP_T, CUBLAS_OP_N, K, M, N, &alpha, B, CUDA_R_32F, N,
        A, CUDA_R_32F, N, &beta, C, CUDA_R_32F, K, rnd_compute, CUBLAS_GEMM_DEFAULT);
}
static void rnd_bias_grad(Rnd* c, cudaStream_t s, const float* dy, float* db, int M, int N) {
    float alpha = 1.f, beta = 0.f;
    cublasSgemv(cublas_handle(s), CUBLAS_OP_N, N, M, &alpha, dy, N, c->ones, 1, &beta, db, 1);
}

static void* rnd_alloc_bytes(long bytes) {
    void* p = NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        fprintf(stderr, "train.rnd: out of GPU memory (%ld bytes)\n", bytes);
        exit(1);
    }
    cudaMemset(p, 0, bytes);
    return p;
}
static float* rnd_alloc(long n) { return (float*)rnd_alloc_bytes(n * sizeof(float)); }

static void rnd_fail(const char* msg) {
    fprintf(stderr, "train.rnd: %s\n", msg);
    exit(1);
}

static Rnd* rnd_create(Hypers* h, int obs_size, unsigned seed, long mb_elems, int rows, int trunk) {
    if (h->rnd != 1) rnd_fail("use 0 (off) or 1 (on)");
    if (!(std::isfinite(h->rnd_scale) && h->rnd_scale > 0)) rnd_fail("rnd_scale must be > 0");
    if (!(std::isfinite(h->rnd_lr) && h->rnd_lr > 0)) rnd_fail("rnd_lr must be > 0");
    if (!(h->rnd_gamma >= 0 && h->rnd_gamma <= 1)) rnd_fail("rnd_gamma must be in [0, 1] (0 = train.gamma)");
    if (!(std::isfinite(h->rnd_grad_clip) && h->rnd_grad_clip >= 0)) rnd_fail("rnd_grad_clip must be >= 0");
    if (!(std::isfinite(h->rnd_reward_clip) && h->rnd_reward_clip >= 0)) rnd_fail("rnd_reward_clip must be >= 0");
    if (!(h->rnd_keep > 0 && h->rnd_keep <= 1)) rnd_fail("rnd_keep must be in (0, 1]");
    if (h->rnd_hidden <= 0 || h->rnd_features <= 0 || h->rnd_rows <= 0 || h->horizon <= 1)
        rnd_fail("rnd_hidden, rnd_features and rnd_rows must be positive and horizon > 1");

    Rnd* c = (Rnd*)calloc(1, sizeof(Rnd));
    c->episodic = h->rnd_episodic; c->normalize = h->rnd_normalize;
    c->D = custom_rnd_input_size(obs_size);
    c->H = h->rnd_hidden; c->F = h->rnd_features; c->T = h->horizon;
    c->R = h->rnd_rows < rows ? h->rnd_rows : rows;
    c->rows = rows; c->trunk = trunk; c->mb_elems = mb_elems;
    c->scale = h->rnd_scale; c->lr = h->rnd_lr;
    c->gamma = h->rnd_gamma > 0 ? h->rnd_gamma : h->gamma;
    c->grad_clip = h->rnd_grad_clip; c->reward_clip = h->rnd_reward_clip;
    c->lambda = h->gae_lambda; c->keep = h->rnd_keep; c->vf_coef = h->vf_coef;

    int D = c->D, H = c->H, F = c->F;
    long N = (long)c->R * c->T, NR = (long)rows * c->T;
    std::mt19937 rng(seed);
    auto init = [&](std::vector<float>& host, long off, long count, long fan_in, float k) {
        std::uniform_real_distribution<float> u(-k / sqrtf((float)fan_in), k / sqrtf((float)fan_in));
        for (long j = 0; j < count; j++) host[off + j] = u(rng);
    };
    long o = 0;
    auto take = [&](long k) { long r = o; o += k; return r; };

    long t = 0;
    c->oV1 = t; t += (long)D * H; c->oc1 = t; t += H; c->oV2 = t; t += (long)H * F; c->oc2 = t; t += F;
    std::vector<float> th(t, 0.f);
    init(th, c->oV1, (long)D * H, D, sqrtf(3.f)); init(th, c->oV2, (long)H * F, H, sqrtf(3.f));
    c->target = rnd_alloc(t);
    cudaMemcpy(c->target, th.data(), t * sizeof(float), cudaMemcpyHostToDevice);

    c->oU1 = take((long)D * H); c->od1 = take(H); c->oU2 = take((long)H * H); c->od2 = take(H);
    c->oU3 = take((long)H * F); c->od3 = take(F);
    std::vector<float> host(o, 0.f);
    init(host, c->oU1, (long)D * H, D, 1.f); init(host, c->oU2, (long)H * H, H, 1.f);
    init(host, c->oU3, (long)H * F, H, 1.f);
    c->nparams = o;
    c->params = rnd_alloc(o); c->grads = rnd_alloc(o); c->adam_m = rnd_alloc(o); c->adam_v = rnd_alloc(o);
    cudaMemcpy(c->params, host.data(), o * sizeof(float), cudaMemcpyHostToDevice);

    c->T1 = rnd_alloc(N * H); c->Tout = rnd_alloc(N * F); c->P1 = rnd_alloc(N * H); c->P2 = rnd_alloc(N * H);
    c->Pout = rnd_alloc(N * F); c->err = rnd_alloc(N); c->dPout = rnd_alloc(N * F);
    c->dP2 = rnd_alloc(N * H); c->dP1 = rnd_alloc(N * H);
    c->obs_mean = (double*)rnd_alloc_bytes(D * sizeof(double));
    c->obs_var = (double*)rnd_alloc_bytes(D * sizeof(double));
    c->obs_sum = (double*)rnd_alloc_bytes(D * sizeof(double));
    c->obs_sq = (double*)rnd_alloc_bytes(D * sizeof(double));
    c->obs_count = (double*)rnd_alloc_bytes(sizeof(double));
    c->wmean = rnd_alloc(D); c->winv = rnd_alloc(D); c->shift = rnd_alloc(D);
    c->part_s = rnd_alloc((long)RND_SLICES * D); c->part_q = rnd_alloc((long)RND_SLICES * D);
    std::vector<float> ones_d(D, 1.f);
    cudaMemcpy(c->winv, ones_d.data(), D * sizeof(float), cudaMemcpyHostToDevice);

    c->step = (int*)rnd_alloc_bytes(sizeof(int));
    c->gpart = rnd_alloc(RND_GBLOCKS); c->gscale = rnd_alloc(1);
    c->X = rnd_alloc(N * D); c->keepw = rnd_alloc(N); c->ones = rnd_alloc(N); c->count = rnd_alloc(1);
    std::vector<float> ones(N, 1.f);
    cudaMemcpy(c->ones, ones.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    c->err_all = rnd_alloc(NR); c->valid_all = rnd_alloc(NR);
    c->state_err_all = rnd_alloc(NR); c->ret_all = rnd_alloc(NR);
    c->rewards_int = (precision_t*)rnd_alloc_bytes(NR * sizeof(precision_t));
    c->filt = rnd_alloc(2L * rows);
    c->norm = (double*)rnd_alloc_bytes(3 * sizeof(double));
    c->log_acc = (double*)rnd_alloc_bytes(RND_L_SLOTS * sizeof(double));
    c->vh_params = rnd_alloc(trunk + 1); c->vh_grads = rnd_alloc(trunk + 1);
    c->vh_m = rnd_alloc(trunk + 1); c->vh_v = rnd_alloc(trunk + 1);
    c->vh_step = (int*)rnd_alloc_bytes(sizeof(int));
    c->v_pred = (precision_t*)rnd_alloc_bytes(mb_elems * sizeof(precision_t));
    c->v_ret = (precision_t*)rnd_alloc_bytes(mb_elems * sizeof(precision_t));
    c->v_adv = (precision_t*)rnd_alloc_bytes(mb_elems * sizeof(precision_t));
    c->zero_dones = (precision_t*)rnd_alloc_bytes(mb_elems * sizeof(precision_t));
    c->v_g = rnd_alloc(mb_elems);

    fprintf(stderr, "[rnd] %d inputs -> %d -> %d target, predictor %d -> %d -> %d -> %d (%ld params); "
        "%d rows x %d (lr %g, keep %g, scale %g, normalize %d, gamma %g, episodic %d)\n",
        D, H, F, D, H, H, F, o, c->R, c->T, c->lr, c->keep, c->scale, c->normalize, c->gamma, c->episodic);
    return c;
}

static void rnd_module_step(Rnd* c, cudaStream_t s) {
    const float* gscale = NULL;
    if (c->grad_clip > 0) {
        rnd_gnorm_partial<<<RND_GBLOCKS, RND_RED, 0, s>>>(c->grads, c->nparams, c->gpart);
        rnd_gnorm_scale<<<1, RND_RED, 0, s>>>(c->gpart, c->grad_clip, c->gscale, c->log_acc);
        gscale = c->gscale;
    }
    rnd_step_inc<<<1, 1, 0, s>>>(c->step);
    rnd_adam<<<rnd_grid(c->nparams), BLOCK_SIZE, 0, s>>>(c->params, c->grads, c->adam_m, c->adam_v,
        c->nparams, c->lr, c->step, gscale);
}

static void rnd_inputs(Rnd* c, const precision_t* obs, int n, cudaStream_t s) {
    custom_rnd_features(c->X, obs, n, s);
    rnd_whiten<<<rnd_grid((long)n * c->D), BLOCK_SIZE, 0, s>>>(c->X, c->wmean, c->winv, (long)n * c->D, c->D);
}

static void rnd_forward(Rnd* c, int n, cudaStream_t s) {
    const float* P = c->params;
    const float* V = c->target;
    int D = c->D, H = c->H, F = c->F;
    rnd_mm(s, c->X, V + c->oV1, c->T1, n, D, H, 0.f);
    rnd_bias_act<<<rnd_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->T1, V + c->oc1, (long)n * H, H, 1);
    rnd_mm(s, c->T1, V + c->oV2, c->Tout, n, H, F, 0.f);
    rnd_bias_act<<<rnd_grid((long)n * F), BLOCK_SIZE, 0, s>>>(c->Tout, V + c->oc2, (long)n * F, F, 0);
    rnd_mm(s, c->X, P + c->oU1, c->P1, n, D, H, 0.f);
    rnd_bias_act<<<rnd_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->P1, P + c->od1, (long)n * H, H, 1);
    rnd_mm(s, c->P1, P + c->oU2, c->P2, n, H, H, 0.f);
    rnd_bias_act<<<rnd_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->P2, P + c->od2, (long)n * H, H, 1);
    rnd_mm(s, c->P2, P + c->oU3, c->Pout, n, H, F, 0.f);
    rnd_bias_act<<<rnd_grid((long)n * F), BLOCK_SIZE, 0, s>>>(c->Pout, P + c->od3, (long)n * F, F, 0);
    rnd_state_err<<<rnd_grid((long)n * 32), BLOCK_SIZE, 0, s>>>(c->Pout, c->Tout, c->err, n, F);
}

static void rnd_stats_chunk(Rnd* c, const precision_t* obs, int rc, bool first, cudaStream_t s) {
    int n = rc * c->T;
    custom_rnd_features(c->X, obs, n, s);
    if (first) rnd_set_shift<<<rnd_grid(c->D), BLOCK_SIZE, 0, s>>>(c->shift, c->X, c->obs_mean, c->obs_count, c->D);
    rnd_obs_partial<<<dim3(rnd_grid(c->D), RND_SLICES), BLOCK_SIZE, 0, s>>>(c->X, c->shift, c->part_s, c->part_q, n, c->D);
    rnd_obs_reduce<<<rnd_grid(c->D), BLOCK_SIZE, 0, s>>>(c->part_s, c->part_q, c->obs_sum, c->obs_sq, c->D);
}

static void rnd_stats_merge(Rnd* c, long n, cudaStream_t s) {
    rnd_obs_merge<<<rnd_grid(c->D), BLOCK_SIZE, 0, s>>>(c->obs_mean, c->obs_var, c->obs_count, c->obs_sum, c->obs_sq,
        c->shift, c->wmean, c->winv, (double)n, c->D);
    rnd_count_add<<<1, 1, 0, s>>>(c->obs_count, (double)n);
}

static void rnd_score_chunk(Rnd* c, const precision_t* obs, const precision_t* terminals, int rc, long gbase,
        cudaStream_t s) {
    int n = rc * c->T;
    rnd_inputs(c, obs, n, s);
    rnd_forward(c, n, s);
    rnd_credit<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(terminals, c->err, c->err_all, c->valid_all, c->state_err_all,
        gbase, n, c->T);
}

static void rnd_train_chunk(Rnd* c, const precision_t* obs, int rc, long gbase, cudaStream_t s) {
    int n = rc * c->T, D = c->D, H = c->H, F = c->F;
    float* P = c->params;
    float* G = c->grads;
    cudaMemsetAsync(c->count, 0, sizeof(float), s);
    rnd_inputs(c, obs, n, s);
    rnd_forward(c, n, s);
    rnd_keep_mask<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(c->keepw, n, c->keep, c->step, gbase, c->count);
    rnd_grad<<<rnd_grid((long)n * F), BLOCK_SIZE, 0, s>>>(c->Pout, c->Tout, c->keepw, c->count, c->dPout, (long)n * F, F);
    rnd_bias_grad(c, s, c->dPout, G + c->od3, n, F);
    rnd_mm_tn(s, c->P2, c->dPout, G + c->oU3, n, H, F, 0.f);
    rnd_mm_nt(s, c->dPout, P + c->oU3, c->dP2, n, F, H, 0.f);
    rnd_elu_back<<<rnd_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->dP2, c->P2, (long)n * H);
    rnd_bias_grad(c, s, c->dP2, G + c->od2, n, H);
    rnd_mm_tn(s, c->P1, c->dP2, G + c->oU2, n, H, H, 0.f);
    rnd_mm_nt(s, c->dP2, P + c->oU2, c->dP1, n, H, H, 0.f);
    rnd_elu_back<<<rnd_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->dP1, c->P1, (long)n * H);
    rnd_bias_grad(c, s, c->dP1, G + c->od1, n, H);
    rnd_mm_tn(s, c->X, c->dP1, G + c->oU1, n, D, H, 0.f);
    rnd_module_step(c, s);
}

static void rnd_train_epoch(Rnd* c, RolloutBuf* r, int rows, int slot, cudaStream_t s) {
    int obs_size = (int)r->observations.shape[2];
    assert(r->observations.shape[1] == c->T && rows == c->rows && slot >= 0 && slot < 2 &&
        "train.rnd: unexpected rollout layout");
    long n = (long)rows * c->T;
    cudaMemsetAsync(c->rewards_int, 0, n * sizeof(precision_t), s);
    cudaMemsetAsync(c->err_all, 0, n * sizeof(float), s);
    cudaMemsetAsync(c->valid_all, 0, n * sizeof(float), s);
    cudaMemsetAsync(c->state_err_all, 0, n * sizeof(float), s);
    auto chunk = [&](int r0, int& rc) { rc = rows - r0 < c->R ? rows - r0 : c->R; return (long)r0 * c->T; };
    int rc;
    for (int r0 = 0; r0 < rows; r0 += c->R) {
        long base = chunk(r0, rc);
        rnd_stats_chunk(c, r->observations.data + base * obs_size, rc, r0 == 0, s);
    }
    rnd_stats_merge(c, n, s);
    for (int r0 = 0; r0 < rows; r0 += c->R) {
        long base = chunk(r0, rc);
        rnd_score_chunk(c, r->observations.data + base * obs_size, r->terminals.data + base, rc, base, s);
    }
    if (c->normalize) {
        rnd_filter<<<rnd_grid(c->rows), BLOCK_SIZE, 0, s>>>(c->err_all, c->filt + (long)slot * c->rows,
            c->ret_all, c->rows, c->T, c->gamma);
        rnd_norm_merge<<<1, RND_RED, 0, s>>>(c->ret_all, n, c->norm);
    }
    rnd_reward<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(c->rewards_int, c->err_all, c->valid_all, c->norm, n, c->scale,
        c->normalize, c->reward_clip);
    for (int r0 = 0; r0 < rows; r0 += c->R) {
        long base = chunk(r0, rc);
        rnd_train_chunk(c, r->observations.data + base * obs_size, rc, base, s);
    }
    rnd_epoch_log<<<1, RND_RED, 0, s>>>(c->err_all, c->valid_all, c->state_err_all, c->rewards_int, n, c->log_acc);
    rnd_max_log<<<1, RND_RED, 0, s>>>(c->err_all, c->ret_all, n, c->normalize, c->log_acc);
}

static void rnd_value_advantage(Rnd* c, const precision_t* h, const precision_t* terminals, const precision_t* imp,
        precision_t* advantages, int dest_off, int Nmb, int Tmb, float rho_clip, float c_clip, cudaStream_t s) {
    int n = Nmb * Tmb;
    assert(n <= c->mb_elems && Tmb == c->T && dest_off + Nmb <= c->rows && h != NULL &&
        "train.rnd: unexpected minibatch");
    rnd_vh_forward<<<rnd_grid((long)n * 32), BLOCK_SIZE, 0, s>>>(h, c->vh_params, c->v_pred, n, c->trunk);
    const precision_t* dones = c->episodic ? terminals : c->zero_dones;
    puff_advantage<<<(Nmb + RND_ADV_THREADS - 1) / RND_ADV_THREADS, RND_ADV_THREADS, 0, s>>>(
        c->v_pred, c->rewards_int + (long)dest_off * Tmb, dones, imp, c->v_adv, c->v_ret,
        c->gamma, c->lambda, rho_clip, c_clip, Nmb, Tmb);
    rnd_vh_loss<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(c->v_pred, c->v_ret, c->v_adv, advantages, c->v_g, n, c->vf_coef);
    rnd_vh_reduce<<<1, RND_RED, 0, s>>>(c->v_g, c->v_pred, c->v_ret, n, c->vh_grads + c->trunk, c->log_acc);
    rnd_vh_wgrad<<<rnd_grid(c->trunk), BLOCK_SIZE, 0, s>>>(c->v_g, h, c->vh_grads, n, c->trunk);
}

static void rnd_value_step(Rnd* c, cudaStream_t s) {
    rnd_step_inc<<<1, 1, 0, s>>>(c->vh_step);
    rnd_adam<<<rnd_grid(c->trunk + 1), BLOCK_SIZE, 0, s>>>(c->vh_params, c->vh_grads, c->vh_m, c->vh_v,
        c->trunk + 1, c->lr, c->vh_step, NULL);
}

static void rnd_log(Rnd* c, Dict* out) {
    double h[RND_L_SLOTS], norm[3];
    cudaMemcpy(h, c->log_acc, sizeof(h), cudaMemcpyDeviceToHost);
    cudaMemcpy(norm, c->norm, sizeof(norm), cudaMemcpyDeviceToHost);
    bool show = c->log_calls < 20 || c->log_calls % 100 == 0;
    c->log_calls++;
    if (show) fprintf(stderr, "[rnd]");
    auto put = [&](const char* name, double v) {
        dict_set(out, name, v);
        if (show) fprintf(stderr, " %s=%.6g", name + 4, v);
    };
    double per = h[RND_L_COUNT] > 0 ? 1.0 / h[RND_L_COUNT] : 0.0;
    put("rnd/predictor_loss", h[RND_L_STATES] > 0 ? h[RND_L_STATE_ERR] / h[RND_L_STATES] : 0.0);
    put("rnd/novelty", h[RND_L_ERR] * per);
    put("rnd/intrinsic_reward", h[RND_L_REWARD] * per);
    put("rnd/value_loss", h[RND_L_VCOUNT] > 0 ? h[RND_L_VLOSS] / h[RND_L_VCOUNT] : 0.0);
    put("rnd/max_error", h[RND_L_MAX_ERR]);
    if (c->grad_clip > 0 && h[RND_L_GSTEPS] > 0) {
        put("rnd/grad_norm", h[RND_L_GNORM] / h[RND_L_GSTEPS]);
        put("rnd/grad_clipped", h[RND_L_GCLIPPED] / h[RND_L_GSTEPS]);
    }
    if (c->normalize) {
        put("rnd/normalizer", sqrt(norm[2]));
        put("rnd/max_return", h[RND_L_MAX_RET]);
    }
    if (show) fprintf(stderr, "\n");
    cudaMemset(c->log_acc, 0, RND_L_SLOTS * sizeof(double));
}
