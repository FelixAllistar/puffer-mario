// GPU Random Network Distillation (Burda et al. 2018).
// Score the whole rollout before any predictor update. Credit the next
// state's error to the preceding action, excluding resets. The intrinsic
// value head shares the policy trunk but leaves extrinsic values untouched.
enum { RND_L_COUNT, RND_L_ERR, RND_L_REWARD, RND_L_STATES, RND_L_STATE_ERR,
    RND_L_VCOUNT, RND_L_VLOSS,
    RND_L_MAX_ERR, RND_L_MAX_RET, RND_L_GNORM, RND_L_GSTEPS, RND_L_GCLIPPED, RND_L_SLOTS };
#define RND_GBLOCKS 256
#define RND_RED 256
#define RND_ADV_THREADS 64
#define RND_SLICES 16

struct RndChunk {
    int offset, count;
};

struct Rnd {
    ncclComm_t comm;
    unsigned epoch;
    int chunks, *host_indices, *indices;
    RndChunk* chunk;
    int episodic, normalize, log_calls;
    int D, H, F, T, R, rows, trunk;
    float scale, lr, gamma, lambda, keep, vf_coef, grad_clip, reward_clip;
    float *gpart, *gscale;
    long nparams;
    float *params, *grads, *adam_m, *adam_v;
    int* step;
    float *X, *ones, *correction, *vh_part;
    float *err_all, *valid_all, *state_err_all, *ret_all;
    precision_t* rewards_int;
    float* filt;
    double *norm, *batch;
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

__global__ void rnd_bias_act(float* y, const float* b, long n, int c, int use_elu) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float z = y[i] + b[i % c];
    y[i] = use_elu ? (z > 0.f ? z : expm1f(z)) : z;
}

__global__ void rnd_elu_back(float* dz, const float* y, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float v = y[i];
    dz[i] *= v > 0.f ? 1.f : (v + 1.f);
}

static bool rnd_kept(float keep, unsigned step, long idx) {
    if (keep >= 1.f) {
        return true;
    }
    unsigned x = step * 0x9E3779B1u ^ ((unsigned)idx + 0x7F4A7C15u)
        ^ (unsigned)(idx >> 32) * 0x85EBCA6Bu;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return (x >> 8) * (1.f / 16777216.f) < keep;
}

__device__ __forceinline__ float rnd_warp_sum(float v) {
    for (int o = 16; o; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    return v;
}

__device__ __forceinline__ void rnd_tree(double* sh, int K, int tid) {
    __syncthreads();
    for (int s = RND_RED / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (int k = 0; k < K; k++) {
                sh[k * RND_RED + tid] += sh[k * RND_RED + tid + s];
            }
        }
        __syncthreads();
    }
}

__global__ void rnd_set_shift(float* shift, const precision_t* obs,
    const double* mean, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) {
        shift[d] = mean ? (float)mean[d] : fpt_rnd_raw(obs, d);
    }
}

__global__ void rnd_obs_partial(const precision_t* obs, const float* shift,
    float* part_s, float* part_q, int n, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (d >= D) {
        return;
    }
    int lo = (int)((long)n * y / RND_SLICES), hi = (int)((long)n * (y + 1) / RND_SLICES);
    float k = shift[d], s = 0.f, q = 0.f;
    for (int i = lo; i < hi; i++) {
        float v = fpt_rnd_raw(obs + (long)i * FPT_OBS, d) - k;
        s += v;
        q += v * v;
    }
    part_s[(long)y * D + d] = s;
    part_q[(long)y * D + d] = q;
}

__global__ void rnd_obs_reduce(const float* part_s, const float* part_q,
    double* sum, double* sq, int D, int n) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) {
        return;
    }
    double s = 0, q = 0;
    for (int y = 0; y < RND_SLICES; y++) {
        s += part_s[(long)y * D + d];
        q += part_q[(long)y * D + d];
    }
    sum[d] += s;
    sq[d] += q;
    if (d == 0) {
        sq[D] += n;
    }
}

__global__ void rnd_obs_merge(double* mean, double* var, const double* count,
    double* sum, double* sq, const float* shift, float* wmean, float* winv, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) {
        return;
    }
    double n = sq[D];
    double ms = sum[d] / n, vb = fmax(sq[d] / n - ms * ms, 0.0), m = shift[d] + ms;
    double c = *count, tot = c + n, delta = m - mean[d];
    mean[d] += delta * n / tot;
    var[d] = (var[d] * c + vb * n + delta * delta * c * n / tot) / tot;
    sum[d] = 0;
    sq[d] = 0;
    wmean[d] = (float)mean[d];
    winv[d] = (float)(1.0 / sqrt(fmax(var[d], 1e-8)));
}

__global__ void rnd_count_add(double* count, double* n) {
    *count += *n;
    *n = 0;
}

__global__ void rnd_state_err(const float* pout, const float* tout, float* err, int n, int F) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (w >= n) {
        return;
    }
    float sq = 0.f;
    for (int j = lane; j < F; j += 32) {
        float d = pout[(long)w * F + j] - tout[(long)w * F + j];
        sq += d * d;
    }
    sq = rnd_warp_sum(sq);
    if (lane == 0) {
        err[w] = sq / F;
    }
}

__global__ void rnd_credit(const precision_t* terminals, const float* err,
    float* err_all, float* valid_all,
    float* state_err_all, long gbase, int n, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float v = i % T < T - 1 && to_float(terminals[i + 1]) == 0.f;
    state_err_all[gbase + i] = err[i];
    valid_all[gbase + i] = v;
    err_all[gbase + i] = v > 0.f ? err[i + 1] : 0.f;
}

__global__ void rnd_grad(const float* pout, const float* tout, float* dpout,
    int k, int F) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < (long)k * F) {
        dpout[i] = 1.f / k * 2.f / F * (pout[i] - tout[i]);
    }
}

__global__ void rnd_filter(const float* err_all, float* filt, float* ret_all,
    int rows, int T, float gamma, const int* perm = nullptr) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    // Only the persistent filter lives in environment order.
    int agent = perm ? perm[r] : r;
    float f = filt[agent];
    for (int t = 0; t < T; t++) {
        f = f * gamma + err_all[(long)r * T + t];
        ret_all[(long)r * T + t] = f;
    }
    filt[agent] = f;
}

__global__ void rnd_norm_local(const float* ret_all, long n, double* batch) {
    __shared__ double sh[2 * RND_RED];
    int tid = threadIdx.x;
    double s = 0, q = 0;
    for (long i = tid; i < n; i += RND_RED) {
        double v = ret_all[i];
        s += v;
        q += v * v;
    }
    sh[tid] = s;
    sh[RND_RED + tid] = q;
    rnd_tree(sh, 2, tid);
    if (tid == 0) {
        batch[0] = sh[0];
        batch[1] = sh[RND_RED];
        batch[2] = n;
    }
}

__global__ void rnd_norm_merge(const double* batch, double* norm) {
    double n = batch[2], m = batch[0] / n;
    double vb = fmax(batch[1] / n - m * m, 0.0);
    double c = norm[0], tot = c + n, delta = m - norm[1];
    norm[1] += delta * n / tot;
    norm[2] = (norm[2] * c + vb * n + delta * delta * c * n / tot) / tot;
    norm[0] = tot;
}

__global__ void rnd_reward(precision_t* rewards_int, const float* err_all,
    const float* valid_all, const double* norm,
    long n, float scale, int normalize, float clip) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n || valid_all[i] <= 0.f) {
        return;
    }
    float r = scale * err_all[i];
    if (normalize) {
        r = (float)(r / sqrt(fmax(norm[2], 1e-8)));
    }
    if (clip > 0.f) {
        r = fminf(r, clip);
    }
    rewards_int[i + 1] = from_float(r);
}

__global__ void rnd_max_log(const float* err_all, const float* ret_all, long n,
    int normalize, double* log_acc) {
    __shared__ float sh[2 * RND_RED];
    int tid = threadIdx.x;
    float a = 0.f, b = 0.f;
    for (long i = tid; i < n; i += RND_RED) {
        a = fmaxf(a, err_all[i]);
        if (normalize) {
            b = fmaxf(b, ret_all[i]);
        }
    }
    sh[tid] = a;
    sh[RND_RED + tid] = b;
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

__global__ void rnd_epoch_log(const float* err_all, const float* valid_all,
    const float* state_err_all,
    const precision_t* rewards_int, long n, double* log_acc) {
    __shared__ double sh[4 * RND_RED];
    int tid = threadIdx.x;
    double a[4] = {0, 0, 0, 0};
    for (long i = tid; i < n; i += RND_RED) {
        a[0] += valid_all[i];
        a[1] += err_all[i];
        a[2] += to_float(rewards_int[i]);
        a[3] += state_err_all[i];
    }
    for (int k = 0; k < 4; k++) {
        sh[k * RND_RED + tid] = a[k];
    }
    rnd_tree(sh, 4, tid);
    if (tid == 0) {
        log_acc[RND_L_COUNT] += sh[0];
        log_acc[RND_L_ERR] += sh[RND_RED];
        log_acc[RND_L_REWARD] += sh[2 * RND_RED];
        log_acc[RND_L_STATE_ERR] += sh[3 * RND_RED];
        log_acc[RND_L_STATES] += n;
    }
}

__global__ void rnd_vh_forward(const precision_t* h, const float* p,
    precision_t* v, int n, int H) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (w >= n) {
        return;
    }
    float s = 0.f;
    for (int j = lane; j < H; j += 32) {
        s += to_float(h[(long)w * H + j]) * p[j];
    }
    s = rnd_warp_sum(s);
    if (lane == 0) {
        v[w] = from_float(s + p[H]);
    }
}

__global__ void rnd_vh_loss(const precision_t* vp, const precision_t* ret,
    const precision_t* adv_int,
    precision_t* adv, float* g, int n, float vf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    g[i] = (1.f / n) * vf * (to_float(vp[i]) - to_float(ret[i]));
    adv[i] = from_float(to_float(adv[i]) + to_float(adv_int[i]));
}

__global__ void rnd_vh_reduce(const float* g, const precision_t* vp,
    const precision_t* ret, int n,
    float* bgrad, double* log_acc) {
    __shared__ double sh[2 * RND_RED];
    int tid = threadIdx.x;
    double s = 0, l = 0;
    for (int i = tid; i < n; i += RND_RED) {
        s += g[i];
        double d = to_float(vp[i]) - to_float(ret[i]);
        l += 0.5 * d * d;
    }
    sh[tid] = s;
    sh[RND_RED + tid] = l;
    rnd_tree(sh, 2, tid);
    if (tid == 0) {
        *bgrad = (float)sh[0];
        log_acc[RND_L_VLOSS] += sh[RND_RED] / fmax((double)n, 1.0);
        log_acc[RND_L_VCOUNT] += 1;
    }
}

#define RND_VH_SLICES 128

__global__ void rnd_vh_partial(const float* g, const precision_t* h,
    float* part, int n, int H) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (j >= H) {
        return;
    }
    float s = 0.f;
    for (int i = y; i < n; i += RND_VH_SLICES) {
        s += g[i] * to_float(h[(long)i * H + j]);
    }
    part[y * H + j] = s;
}

__global__ void rnd_vh_wgrad(const float* part, float* wgrad, int H) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) {
        return;
    }
    float s = 0.f;
    for (int y = 0; y < RND_VH_SLICES; y++) {
        s += part[y * H + j];
    }
    wgrad[j] = s;
}

__global__ void rnd_step_inc(int* step, float* correction) {
    float t = ++*step;
    correction[0] = 1.f - powf(0.9f, t);
    correction[1] = 1.f - powf(0.999f, t);
}

__global__ void rnd_gnorm_partial(const float* g, long n, float* part) {
    __shared__ double sh[RND_RED];
    int tid = threadIdx.x;
    double q = 0;
    for (long i = (long)blockIdx.x * RND_RED + tid; i < n; i += (long)RND_GBLOCKS * RND_RED) {
        q += (double)g[i] * g[i];
    }
    sh[tid] = q;
    rnd_tree(sh, 1, tid);
    if (tid == 0) {
        part[blockIdx.x] = (float)sh[0];
    }
}

__global__ void rnd_gnorm_scale(const float* part, float clip, float* scale, double* log_acc) {
    __shared__ double sh[RND_RED];
    int tid = threadIdx.x;
    sh[tid] = tid < RND_GBLOCKS ? part[tid] : 0.0;
    rnd_tree(sh, 1, tid);
    if (tid == 0) {
        double norm = sqrt(sh[0]);
        *scale = norm > clip ? (float)(clip / norm) : 1.f;
        log_acc[RND_L_GNORM] += norm;
        log_acc[RND_L_GSTEPS] += 1;
        log_acc[RND_L_GCLIPPED] += norm > clip;
    }
}

__global__ void rnd_adam(float* p, const float* g, float* m, float* v, long n,
    float lr, const float* correction, const float* gscale) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float gi = gscale ? g[i] * *gscale : g[i];
    float mi = m[i] = b1 * m[i] + (1.f - b1) * gi;
    float vi = v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
    p[i] -= lr * (mi / correction[0]) / (sqrtf(vi / correction[1]) + eps);
}

static unsigned rnd_grid(long n) {
    return (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
}

static void rnd_update(Rnd* c, int* step, float* p, float* g, float* m, float* v,
    long n, const float* scale, cudaStream_t s) {
    // Both optimizers run sequentially on the learner stream.
    rnd_step_inc<<<1, 1, 0, s>>>(step, c->correction);
    rnd_adam<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(
        p, g, m, v, n, c->lr, c->correction, scale);
}

static cublasComputeType_t rnd_compute = CUBLAS_COMPUTE_32F_FAST_TF32;
static void rnd_mm(cudaStream_t s, const float* A, const float* B, float* C,
    int M, int K, int N, float beta) {
    float alpha = 1.f;
    cublasGemmEx(cublas_handle(s), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F, N,
        A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N, rnd_compute, CUBLAS_GEMM_DEFAULT);
}

static void rnd_mm_tn(cudaStream_t s, const float* A, const float* B, float* C,
    int M, int K, int N, float beta) {
    float alpha = 1.f;
    cublasGemmEx(cublas_handle(s), CUBLAS_OP_N, CUBLAS_OP_T, N, K, M, &alpha, B, CUDA_R_32F, N,
        A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N, rnd_compute, CUBLAS_GEMM_DEFAULT);
}

static void rnd_mm_nt(cudaStream_t s, const float* A, const float* B, float* C,
    int M, int N, int K, float beta) {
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

static float* rnd_alloc(long n) {
    return (float*)rnd_alloc_bytes(n * sizeof(float));
}

// MT19937 and the single-draw float mapping of libstdc++ uniform_real_distribution.
struct RndMt {
    unsigned state[624];
    int pos;
};

static void rnd_init(RndMt* mt, float* w, long n, int fan, float gain) {
    float bound = gain / sqrtf((float)fan);
    for (long j = 0; j < n; j++) {
        unsigned* a = mt->state;
        int i = mt->pos;
        unsigned v = (a[i] & 0x80000000u) | (a[(i + 1) % 624] & 0x7fffffffu);
        unsigned x = a[i] = a[(i + 397) % 624] ^ (v >> 1) ^ ((v & 1) ? 0x9908b0dfu : 0);
        mt->pos = (i + 1) % 624;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680u;
        x ^= (x << 15) & 0xefc60000u;
        x ^= x >> 18;
        float u = x * (1.f / 4294967296.f);
        if (u == 1.f) {
            u = nextafterf(1.f, 0.f);
        }
        w[j] = u * (2.f * bound) - bound;
    }
}

static Rnd* rnd_create(Hypers* h, int obs_size, unsigned seed, long mb_elems,
    int rows, int trunk, ncclComm_t comm, cudaStream_t stream) {
    assert(h->rnd == 1 && rows > 0 && trunk > 0);
    assert(isfinite(h->rnd_scale) && h->rnd_scale > 0);
    assert(isfinite(h->rnd_lr) && h->rnd_lr > 0);
    assert(h->rnd_gamma >= 0 && h->rnd_gamma <= 1);
    assert(isfinite(h->rnd_grad_clip) && h->rnd_grad_clip >= 0);
    assert(isfinite(h->rnd_reward_clip) && h->rnd_reward_clip >= 0);
    assert(h->rnd_keep > 0 && h->rnd_keep <= 1);
    assert(h->rnd_hidden > 0 && h->rnd_features > 0 && h->rnd_rows > 0 && h->horizon > 1);
    assert((h->world_size > 1) == (comm != NULL));

    Rnd* c = (Rnd*)calloc(1, sizeof(Rnd));
    c->episodic = h->rnd_episodic;
    c->normalize = h->rnd_normalize;
    c->D = custom_rnd_input_size(obs_size);
    c->H = h->rnd_hidden;
    c->F = h->rnd_features;
    c->T = h->horizon;
    c->R = h->rnd_rows < rows ? h->rnd_rows : rows;
    c->rows = rows;
    c->trunk = trunk;
    c->mb_elems = mb_elems;
    c->scale = h->rnd_scale;
    c->lr = h->rnd_lr;
    c->gamma = h->rnd_gamma > 0 ? h->rnd_gamma : h->gamma;
    c->grad_clip = h->rnd_grad_clip;
    c->reward_clip = h->rnd_reward_clip;
    c->lambda = h->gae_lambda;
    c->keep = h->rnd_keep;
    c->vf_coef = h->vf_coef;

    int D = c->D, H = c->H, F = c->F;
    long N = (long)c->R * c->T, NR = (long)rows * c->T;
    assert(NR <= INT_MAX);
    c->comm = comm;
    c->chunks = (rows - 1) / c->R + 1;
    size_t bytes = NR * sizeof(int) + c->chunks * sizeof(RndChunk);
    cudaError_t status = cudaHostAlloc(&c->host_indices, bytes, cudaHostAllocDefault);
    assert(status == cudaSuccess);
    c->chunk = (RndChunk*)(c->host_indices + NR);
    c->indices = (int*)rnd_alloc_bytes(NR * sizeof(int));

    c->oc1 = c->od1 = (long)D * H;
    c->oV2 = c->oU2 = c->oc1 + H;
    c->oc2 = c->oV2 + (long)H * F;
    c->od2 = c->oU2 + (long)H * H;
    c->oU3 = c->od2 + H;
    c->od3 = c->oU3 + (long)H * F;
    long t = c->oc2 + F, o = c->od3 + F;
    c->target = rnd_alloc(t);
    c->nparams = o;
    c->params = rnd_alloc(o);
    c->grads = rnd_alloc(o);
    c->adam_m = rnd_alloc(o);
    c->adam_v = rnd_alloc(o);
    if (h->rank == 0) {
        RndMt mt = {};
        mt.state[0] = seed;
        for (unsigned i = 1; i < 624; i++) {
            unsigned x = mt.state[i - 1];
            mt.state[i] = 1812433253u * (x ^ (x >> 30)) + i;
        }
        float* host = (float*)calloc(t + o, sizeof(float));
        rnd_init(&mt, host, (long)D * H, D, sqrtf(3.f));
        rnd_init(&mt, host + c->oV2, (long)H * F, H, sqrtf(3.f));
        rnd_init(&mt, host + t, (long)D * H, D, 1.f);
        rnd_init(&mt, host + t + c->oU2, (long)H * H, H, 1.f);
        rnd_init(&mt, host + t + c->oU3, (long)H * F, H, 1.f);
        cudaMemcpy(c->target, host, t * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(c->params, host + t, o * sizeof(float), cudaMemcpyHostToDevice);
        free(host);
    }

    c->T1 = rnd_alloc(N * H);
    c->Tout = rnd_alloc(N * F);
    c->P1 = rnd_alloc(N * H);
    c->P2 = rnd_alloc(N * H);
    c->Pout = rnd_alloc(N * F);
    c->err = rnd_alloc(N);
    c->dPout = rnd_alloc(N * F);
    c->dP2 = rnd_alloc(N * H);
    c->dP1 = rnd_alloc(N * H);
    c->obs_mean = (double*)rnd_alloc_bytes(D * sizeof(double));
    c->obs_var = (double*)rnd_alloc_bytes(D * sizeof(double));
    // Single collective for [sum[D], squared sum[D], count].
    c->obs_sum = (double*)rnd_alloc_bytes((2 * D + 1) * sizeof(double));
    c->obs_sq = c->obs_sum + D;
    c->obs_count = (double*)rnd_alloc_bytes(sizeof(double));
    c->wmean = rnd_alloc(D);
    c->winv = rnd_alloc(D);
    c->shift = rnd_alloc(D);
    c->part_s = rnd_alloc((long)RND_SLICES * D);
    c->part_q = rnd_alloc((long)RND_SLICES * D);
    c->correction = rnd_alloc(2);
    c->vh_part = rnd_alloc((long)trunk * RND_VH_SLICES);
    c->step = (int*)rnd_alloc_bytes(sizeof(int));
    c->gpart = rnd_alloc(RND_GBLOCKS);
    c->gscale = rnd_alloc(1);
    c->X = rnd_alloc(N * D);
    c->ones = rnd_alloc(N);
    float* ones = (float*)malloc(N * sizeof(float));
    for (long i = 0; i < N; i++) {
        ones[i] = 1.f;
    }
    cudaMemcpy(c->ones, ones, N * sizeof(float), cudaMemcpyHostToDevice);
    free(ones);
    c->err_all = rnd_alloc(NR);
    c->valid_all = rnd_alloc(NR);
    c->state_err_all = rnd_alloc(NR);
    c->ret_all = rnd_alloc(NR);
    c->rewards_int = (precision_t*)rnd_alloc_bytes(NR * sizeof(precision_t));
    c->filt = rnd_alloc(rows);
    c->norm = (double*)rnd_alloc_bytes(6 * sizeof(double));
    c->batch = c->norm + 3;
    c->log_acc = (double*)rnd_alloc_bytes(RND_L_SLOTS * sizeof(double));
    c->vh_params = rnd_alloc(trunk + 1);
    c->vh_grads = rnd_alloc(trunk + 1);
    c->vh_m = rnd_alloc(trunk + 1);
    c->vh_v = rnd_alloc(trunk + 1);
    c->vh_step = (int*)rnd_alloc_bytes(sizeof(int));
    c->v_pred = (precision_t*)rnd_alloc_bytes(mb_elems * sizeof(precision_t));
    c->v_ret = (precision_t*)rnd_alloc_bytes(mb_elems * sizeof(precision_t));
    c->v_adv = (precision_t*)rnd_alloc_bytes(mb_elems * sizeof(precision_t));
    c->zero_dones = (precision_t*)rnd_alloc_bytes(mb_elems * sizeof(precision_t));
    c->v_g = rnd_alloc(mb_elems);

    // Init uses the default stream, while training may be nonblocking.
    cudaStreamSynchronize(0);
    if (comm) {
        // Identical chunk boundaries, keep probability and update schedule
        // imply identical positions on every rank, including empty chunks.
        double config[] = {D, H, F, rows, c->R, c->T, c->keep, c->normalize,
            trunk, mb_elems, h->minibatch_size, h->replay_ratio, h->cudagraphs,
            h->async, h->total_timesteps, h->num_buffers, c->lr, c->grad_clip,
            c->gamma, c->scale, c->reward_clip, c->episodic, c->vf_coef, c->lambda};
        int count = sizeof(config) / sizeof(double);
        double* all = (double*)malloc(h->world_size * sizeof(config));
        double* device = (double*)rnd_alloc_bytes(h->world_size * sizeof(config));
        cudaMemcpyAsync(device + h->rank * count, config, sizeof(config),
            cudaMemcpyHostToDevice, stream);
        ncclResult_t result = ncclAllGather(device + h->rank * count,
            device, count, ncclDouble, comm, stream);
        assert(result == ncclSuccess);
        cudaMemcpyAsync(all, device, h->world_size * sizeof(config),
            cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        for (int i = 0; i < h->world_size; i++) {
            assert(memcmp(config, all + i * count, sizeof(config)) == 0);
        }
        free(all);
        cudaFree(device);
        result = ncclBroadcast(c->target, c->target, t, ncclFloat, 0, comm, stream);
        assert(result == ncclSuccess);
        result = ncclBroadcast(c->params, c->params, o, ncclFloat, 0, comm, stream);
        assert(result == ncclSuccess);
    }
    if (h->rank == 0) {
        fprintf(stderr, "[rnd] %d inputs -> %d -> %d target, predictor "
            "%d -> %d -> %d -> %d (%ld params); %d rows x %d "
            "(lr %g, keep %g, scale %g, normalize %d, gamma %g, episodic %d)\n",
            D, H, F, D, H, H, F, o, c->R, c->T, c->lr, c->keep,
            c->scale, c->normalize, c->gamma, c->episodic);
    }
    return c;
}

static void rnd_forward(Rnd* c, const precision_t* obs, int n,
    const int* indices, cudaStream_t s) {
    custom_rnd_features(c->X, obs, n, indices, c->wmean, c->winv, s);
    const float* P = c->params;
    const float* V = c->target;
    int D = c->D, H = c->H, F = c->F;
    rnd_mm(s, c->X, V + c->oV1, c->T1, n, D, H, 0.f);
    rnd_bias_act<<<rnd_grid((long)n * H), BLOCK_SIZE, 0, s>>>(
        c->T1, V + c->oc1, (long)n * H, H, 1);
    rnd_mm(s, c->T1, V + c->oV2, c->Tout, n, H, F, 0.f);
    rnd_bias_act<<<rnd_grid((long)n * F), BLOCK_SIZE, 0, s>>>(
        c->Tout, V + c->oc2, (long)n * F, F, 0);
    rnd_mm(s, c->X, P + c->oU1, c->P1, n, D, H, 0.f);
    rnd_bias_act<<<rnd_grid((long)n * H), BLOCK_SIZE, 0, s>>>(
        c->P1, P + c->od1, (long)n * H, H, 1);
    rnd_mm(s, c->P1, P + c->oU2, c->P2, n, H, H, 0.f);
    rnd_bias_act<<<rnd_grid((long)n * H), BLOCK_SIZE, 0, s>>>(
        c->P2, P + c->od2, (long)n * H, H, 1);
    rnd_mm(s, c->P2, P + c->oU3, c->Pout, n, H, F, 0.f);
    rnd_bias_act<<<rnd_grid((long)n * F), BLOCK_SIZE, 0, s>>>(
        c->Pout, P + c->od3, (long)n * F, F, 0);
}

static void rnd_train_chunk(Rnd* c, const precision_t* obs, const int* indices,
    int n, cudaStream_t s) {
    int D = c->D, H = c->H, F = c->F;
    float* P = c->params;
    float* G = c->grads;
    rnd_forward(c, obs, n, indices, s);
    rnd_grad<<<rnd_grid((long)n * F), BLOCK_SIZE, 0, s>>>(
        c->Pout, c->Tout, c->dPout, n, F);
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
}

static void rnd_train_epoch(Rnd* c, RolloutBuf* r, int rows, cudaStream_t s, const int* perm = nullptr) {
    assert(r->observations.shape[0] == rows && rows == c->rows);
    assert(r->observations.shape[1] == c->T && r->observations.shape[2] == FPT_OBS);
    const precision_t* obs = r->observations.data;
    int D = c->D, n = rows * c->T, size = c->R * c->T;
    int kept = 0;
    // Every chunk advances Adam, so its pre-update step is known without
    // reading the device. train_impl synchronizes before reusing pinned storage.
    for (int j = 0; j < c->chunks; j++) {
        int base = j * size, end = base + min(size, n - base);
        int offset = kept;
        for (int i = base; i < end; i++) {
            if (rnd_kept(c->keep, c->epoch * c->chunks + j, i)) {
                c->host_indices[kept++] = i;
            }
        }
        c->chunk[j].offset = offset;
        c->chunk[j].count = kept - offset;
    }
    cudaMemcpyAsync(c->indices, c->host_indices, kept * sizeof(int),
        cudaMemcpyHostToDevice, s);
    cudaMemsetAsync(c->rewards_int, 0, n * sizeof(precision_t), s);
    rnd_set_shift<<<rnd_grid(D), BLOCK_SIZE, 0, s>>>(
        c->shift, obs, c->epoch ? c->obs_mean : NULL, D);
    if (c->comm && !c->epoch) {
        ncclResult_t result = ncclBroadcast(c->shift, c->shift, D,
            ncclFloat, 0, c->comm, s);
        assert(result == ncclSuccess);
    }
    c->epoch++;
    dim3 grid(rnd_grid(D), RND_SLICES);
    for (int j = 0; j < c->chunks; j++) {
        int base = j * size, m = min(size, n - base);
        rnd_obs_partial<<<grid, BLOCK_SIZE, 0, s>>>(obs + (long)base * FPT_OBS,
            c->shift, c->part_s, c->part_q, m, D);
        rnd_obs_reduce<<<rnd_grid(D), BLOCK_SIZE, 0, s>>>(
            c->part_s, c->part_q, c->obs_sum, c->obs_sq, D, m);
    }
    if (c->comm) {
        ncclResult_t result = ncclAllReduce(c->obs_sum, c->obs_sum,
            2 * D + 1, ncclDouble, ncclSum, c->comm, s);
        assert(result == ncclSuccess);
    }
    rnd_obs_merge<<<rnd_grid(D), BLOCK_SIZE, 0, s>>>(c->obs_mean, c->obs_var,
        c->obs_count, c->obs_sum, c->obs_sq, c->shift, c->wmean, c->winv, D);
    rnd_count_add<<<1, 1, 0, s>>>(c->obs_count, c->obs_sq + D);

    for (int j = 0; j < c->chunks; j++) {
        int base = j * size, m = min(size, n - base);
        rnd_forward(c, obs + (long)base * FPT_OBS, m, NULL, s);
        rnd_state_err<<<rnd_grid((long)m * 32), BLOCK_SIZE, 0, s>>>(
            c->Pout, c->Tout, c->err, m, c->F);
        rnd_credit<<<rnd_grid(m), BLOCK_SIZE, 0, s>>>(r->terminals.data + base,
            c->err, c->err_all, c->valid_all, c->state_err_all, base, m, c->T);
    }
    if (c->normalize) {
        rnd_filter<<<rnd_grid(rows), BLOCK_SIZE, 0, s>>>(
            c->err_all, c->filt, c->ret_all, rows, c->T, c->gamma, perm);
        rnd_norm_local<<<1, RND_RED, 0, s>>>(c->ret_all, n, c->batch);
        if (c->comm) {
            ncclResult_t result = ncclAllReduce(c->batch, c->batch, 3,
                ncclDouble, ncclSum, c->comm, s);
            assert(result == ncclSuccess);
        }
        rnd_norm_merge<<<1, 1, 0, s>>>(c->batch, c->norm);
    }
    rnd_reward<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(c->rewards_int, c->err_all,
        c->valid_all, c->norm, n, c->scale, c->normalize, c->reward_clip);

    for (int j = 0; j < c->chunks; j++) {
        RndChunk chunk = c->chunk[j];
        if (chunk.count) {
            rnd_train_chunk(c, obs, c->indices + chunk.offset, chunk.count, s);
        } else {
            // Dense Mario still decays momentum and applies Adam on empty chunks.
            cudaMemsetAsync(c->grads, 0, c->nparams * sizeof(float), s);
        }
        if (c->comm) {
            ncclResult_t result = ncclAllReduce(c->grads, c->grads, c->nparams,
                ncclFloat, ncclAvg, c->comm, s);
            assert(result == ncclSuccess);
        }
        const float* scale = NULL;
        if (c->grad_clip > 0) {
            rnd_gnorm_partial<<<RND_GBLOCKS, RND_RED, 0, s>>>(
                c->grads, c->nparams, c->gpart);
            rnd_gnorm_scale<<<1, RND_RED, 0, s>>>(
                c->gpart, c->grad_clip, c->gscale, c->log_acc);
            scale = c->gscale;
        }
        rnd_update(c, c->step, c->params, c->grads, c->adam_m, c->adam_v,
            c->nparams, scale, s);
    }
    rnd_epoch_log<<<1, RND_RED, 0, s>>>(c->err_all, c->valid_all,
        c->state_err_all, c->rewards_int, n, c->log_acc);
    rnd_max_log<<<1, RND_RED, 0, s>>>(
        c->err_all, c->ret_all, n, c->normalize, c->log_acc);
}

static void rnd_value_advantage(Rnd* c, const precision_t* h,
    const precision_t* terminals, const precision_t* imp,
    precision_t* advantages, int dest_off, int Nmb, int Tmb, float rho_clip,
    float c_clip, cudaStream_t s) {
    int n = Nmb * Tmb;
    assert(n <= c->mb_elems && Tmb == c->T && dest_off + Nmb <= c->rows && h != NULL &&
        "train.rnd: unexpected minibatch");
    rnd_vh_forward<<<rnd_grid((long)n * 32), BLOCK_SIZE, 0, s>>>(
        h, c->vh_params, c->v_pred, n, c->trunk);
    const precision_t* dones = c->episodic ? terminals : c->zero_dones;
    puff_advantage<<<(Nmb + RND_ADV_THREADS - 1) / RND_ADV_THREADS, RND_ADV_THREADS, 0, s>>>(
        c->v_pred, c->rewards_int + (long)dest_off * Tmb, dones, imp, c->v_adv, c->v_ret,
        c->gamma, c->lambda, rho_clip, c_clip, Nmb, Tmb);
    rnd_vh_loss<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(
        c->v_pred, c->v_ret, c->v_adv, advantages, c->v_g, n, c->vf_coef);
    rnd_vh_reduce<<<1, RND_RED, 0, s>>>(
        c->v_g, c->v_pred, c->v_ret, n, c->vh_grads + c->trunk, c->log_acc);
    dim3 grid((c->trunk + 63) / 64, RND_VH_SLICES);
    rnd_vh_partial<<<grid, 64, 0, s>>>(c->v_g, h, c->vh_part, n, c->trunk);
    rnd_vh_wgrad<<<rnd_grid(c->trunk), BLOCK_SIZE, 0, s>>>(
        c->vh_part, c->vh_grads, c->trunk);
}

static void rnd_put(Dict* out, bool show, const char* name, double v) {
    dict_set(out, name, v);
    if (show) {
        fprintf(stderr, " %s=%.6g", name + 4, v);
    }
}

static void rnd_log(Rnd* c, Dict* out) {
    double h[RND_L_SLOTS], norm[3];
    cudaMemcpy(h, c->log_acc, sizeof(h), cudaMemcpyDeviceToHost);
    cudaMemcpy(norm, c->norm, sizeof(norm), cudaMemcpyDeviceToHost);
    bool show = c->log_calls < 20 || c->log_calls % 100 == 0;
    c->log_calls++;
    if (show) {
        fprintf(stderr, "[rnd]");
    }
    double per = h[RND_L_COUNT] > 0 ? 1.0 / h[RND_L_COUNT] : 0.0;
    rnd_put(out, show, "rnd/predictor_loss",
        h[RND_L_STATES] > 0 ? h[RND_L_STATE_ERR] / h[RND_L_STATES] : 0.0);
    rnd_put(out, show, "rnd/novelty", h[RND_L_ERR] * per);
    rnd_put(out, show, "rnd/intrinsic_reward", h[RND_L_REWARD] * per);
    rnd_put(out, show, "rnd/value_loss",
        h[RND_L_VCOUNT] > 0 ? h[RND_L_VLOSS] / h[RND_L_VCOUNT] : 0.0);
    rnd_put(out, show, "rnd/max_error", h[RND_L_MAX_ERR]);
    if (c->grad_clip > 0 && h[RND_L_GSTEPS] > 0) {
        rnd_put(out, show, "rnd/grad_norm", h[RND_L_GNORM] / h[RND_L_GSTEPS]);
        rnd_put(out, show, "rnd/grad_clipped", h[RND_L_GCLIPPED] / h[RND_L_GSTEPS]);
    }
    if (c->normalize) {
        rnd_put(out, show, "rnd/normalizer", sqrt(norm[2]));
        rnd_put(out, show, "rnd/max_return", h[RND_L_MAX_RET]);
    }
    if (show) {
        fprintf(stderr, "\n");
    }
    cudaMemset(c->log_acc, 0, RND_L_SLOTS * sizeof(double));
}
