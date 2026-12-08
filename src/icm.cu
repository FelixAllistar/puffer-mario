// Curiosity rewards (train.icm): a separate fp32 network beside the policy, trained on every rollout, whose prediction
// error is an intrinsic reward, plus a second value head for that reward. x(s) = the env's input features for state s
// (custom_icm_features).
//
// train.icm = 1: Intrinsic Curiosity Module (Pathak, Agrawal, Efros and Darrell 2017, "Curiosity-driven Exploration by
// Self-supervised Prediction", arXiv 1705.05363), following their released code (pathak22/noreward-rl):
//   encoder   phi(s) = ELU(W2 ELU(W1 x(s) + b1) + b2)   (theirs: 4 ELU convs on 42x42 frames -> 288 features)
//   inverse   logits(a | phi(s), phi(s')) = Wi2 ReLU(Wia phi(s) + Wib phi(s') + bi1) + bi2, cross-entropy L_I
//   forward   f(phi(s), a) = Wf2 ReLU(Wfa phi(s) + Wfb onehot(a) + bf1) + bf2, L_F = 1/2 ||f - phi(s')||^2
// Loss (1 - beta) L_I + beta L_F (beta 0.2), Adam (their lr 1e-4); both losses train the encoder. Their gradient is that
// of 200 x the loss, clipped to global norm 40, i.e. the mean loss's gradient clipped to norm 0.2 (icm_grad_clip).
// Init as theirs: Glorot uniform encoder, heads with each output unit's weights of L2 norm 0.01. Their reward is 0.01
// x L_F (icm_scale), with the env reward + bonus clipped to [-1, 1] (here: the bonus capped at icm_reward_clip; the
// env reward is left as it is). The error of the action at t is L_F(t). Their Adam batch was a 20-step A3C rollout;
// here it is icm_rows x horizon transitions.
//
// train.icm = 2: Random Network Distillation (Burda, Edwards, Storkey and Klimov 2018, "Exploration by Random Network
// Distillation", arXiv 1810.12894). A fixed random target g(s) = V2 ELU(V1 z(s) + c1) + c2 and a trained predictor
// p(s) = U3 ELU(U2 ELU(U1 z(s) + d1) + d2) + d3 (one layer deeper, as in the paper). e(s) = mean_j (p_j(s) - g_j(s))^2;
// the error of the action at t is e(s_{t+1}), the novelty of where it led. The predictor trains on the rollout's
// states (mean e, Adam). As in the paper the inputs are whitened by running per-feature means and variances and clipped
// to [-5, 5]; here the statistics take in each rollout before it is scored (the paper seeds them with a random agent).
//
// Rewards (both): every error of a rollout comes from one snapshot of the module, before it trains on that rollout
// (pass 1 scores all rows, pass 2 trains). The intrinsic reward of the action at t is icm_scale x its error, stored at
// t + 1 in a separate fp32 -> precision_t buffer (the trainer's rewards[t + 1] convention): the env's rewards, their
// reward_clip and the policy's value are untouched. A transition into a reset (terminals[t + 1] = 1) and the horizon's
// last action get no intrinsic reward and are not trained on (ICM): with practice starts all over the game a reset jumps
// to an unrelated state, and its error would pay for dying.
// icm_normalize = 1 divides the errors by the running std of the discounted intrinsic return (a per-row forward filter
// with icm_gamma that runs across rollouts and resets, as in both Burda et al. papers), so icm_scale is the reward's
// size relative to it; 0 is the raw icm_scale x error (Pathak et al.).
//
// Value (RND's two heads): the policy keeps its own value for the env reward (episodic as always; it is also the value
// the env's teacher / pool sees). A second head V_int(s) = w . h(s) + b on the policy trunk's output h (the decoder's
// input) predicts the intrinsic return, with GAE at icm_gamma and the trainer's gae_lambda; the PPO advantage is the sum
// of the two. Its loss is vf_coef x 1/2 (V_int - R_int)^2 (no value clipping); the gradient reaches the trunk, and w, b
// train with their own Adam (icm_lr). icm_episodic = 0 makes only the intrinsic return non-episodic (it runs on past
// resets, as in the RND paper and the "no done" setting of Burda, Edwards, Pathak et al. 2018, arXiv 1808.04355).
// The head is not part of the policy checkpoint, so checkpoints and their evaluation are unchanged.
//
// Each Adam step of the module uses icm_rows rollout rows (icm_rows x horizon transitions); icm_keep < 1 trains on that
// random share of them (RND trains its predictor on a share so it learns at the rate of 32 envs). Everything reduces
// in a fixed order, so runs are reproducible. Not saved: a resumed run would start a new module, so base.resume refuses
// train.icm; more than one GPU is refused too (nothing is all-reduced).
#include <random>
#include <vector>

enum { ICM_METHOD_ICM = 1, ICM_METHOD_RND = 2 };
// Log accumulators since the last log (device doubles).
enum { ICM_L_COUNT, ICM_L_ERR, ICM_L_INV, ICM_L_REWARD, ICM_L_STATES, ICM_L_STATE_ERR, ICM_L_VCOUNT, ICM_L_VLOSS,
    ICM_L_MAX_ERR, ICM_L_MAX_RET, ICM_L_GNORM, ICM_L_GSTEPS, ICM_L_GCLIPPED, ICM_L_SLOTS };
#define ICM_GBLOCKS 256       // blocks of the gradient-norm partial sums
#define ICM_RED 256           // threads of the single-block fixed-order reductions
#define ICM_ADV_THREADS 64    // as train_epoch_gpu's puff_advantage launch

struct Icm {
    int method, episodic, normalize, log_calls;
    int D, H, F, A, T, R, rows, rows_cap, trunk;  // inputs, hidden, features, actions, horizon, rows per step,
                                                  // learner rows, rollout rows with pad, policy trunk width
    float scale, beta, lr, gamma, lambda, keep, vf_coef, grad_clip, reward_clip;
    float *gpart, *gscale;  // gradient-norm clip: per-block squared sums, then the step's scale
    long nparams;
    float *params, *grads, *adam_m, *adam_v;  // the trained network (ICM: all of it; RND: the predictor)
    int* step;                                // its Adam steps
    // One step's scratch (R x T transitions).
    float *X, *valid, *keepw, *ones, *count, *lf;
    // The whole rollout (rows_cap x T).
    float *err_all, *valid_all, *inv_all, *state_err_all, *ret_all;
    precision_t* rewards_int;
    float* filt;           // [2][rows_cap] reward forward filter per async slot and row
    double* norm;          // count, mean, var of the filtered intrinsic returns
    double* log_acc;       // [ICM_L_SLOTS]
    // ICM
    long oW1, ob1, oW2, ob2, oWia, oWib, obi1, oWi2, obi2, oWfa, oWfb, obf1, oWf2, obf2;
    float *H1, *Phi, *G1, *Logits, *K1, *Fp, *OH;
    float *dH1, *dPhi, *dG1, *dLogits, *dK1, *dFp;
    int* act;
    // RND
    float* target;                       // fixed
    long oV1, oc1, oV2, oc2;             // in target
    long oU1, od1, oU2, od2, oU3, od3;   // in params
    float *T1, *Tout, *P1, *P2, *Pout, *err, *dPout, *dP2, *dP1;
    double *obs_mean, *obs_var, *obs_count, *obs_sum, *obs_sq;
    float *wmean, *winv, *shift, *part_s, *part_q;  // whitening as floats; the statistics' shift and slice sums
    // Intrinsic value head: [w (trunk), b].
    float *vh_params, *vh_grads, *vh_m, *vh_v;
    int* vh_step;
    long mb_elems;                       // a PPO minibatch's rows x horizon
    precision_t *v_pred, *v_ret, *v_adv, *zero_dones;
    float* v_g;                          // dLoss / dV_int per minibatch element
};

__device__ __forceinline__ float icm_elu(float z) { return z > 0.f ? z : expm1f(z); }

enum { ICM_LINEAR = 0, ICM_ELU = 1, ICM_RELU = 2 };
__global__ void icm_bias_act(float* y, const float* b, long n, int c, int act) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float z = y[i] + b[i % c];
    y[i] = act == ICM_ELU ? icm_elu(z) : act == ICM_RELU ? fmaxf(z, 0.f) : z;
}

// dz *= act'(z), from the activation's output y: ELU 1 where y > 0, else y + 1 (= exp(z)); ReLU 1 where y > 0.
__global__ void icm_act_back(float* dz, const float* y, long n, int act) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = y[i];
    dz[i] *= v > 0.f ? 1.f : act == ICM_ELU ? v + 1.f : 0.f;
}

// 1 for an action whose outcome is in the same row and is not a reset.
__device__ __forceinline__ float icm_valid(const precision_t* terminals, int i, int T) {
    return (i % T < T - 1 && to_float(terminals[i + 1]) == 0.f) ? 1.f : 0.f;
}

// icm_keep: a fixed hash of (Adam step, rollout index), so the kept share is reproducible and differs per step.
__device__ __forceinline__ bool icm_kept(float keep, int step, long idx) {
    if (keep >= 1.f) return true;
    unsigned x = (unsigned)step * 0x9E3779B1u ^ ((unsigned)idx + 0x7F4A7C15u) ^ (unsigned)(idx >> 32) * 0x85EBCA6Bu;
    x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16;
    return (x >> 8) * (1.f / 16777216.f) < keep;
}

__device__ __forceinline__ float icm_warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float icm_warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// Fixed-order tree over K arrays of ICM_RED doubles in shared memory (one block of ICM_RED threads).
__device__ __forceinline__ void icm_tree(double* sh, int K, int tid) {
    __syncthreads();
    for (int s = ICM_RED / 2; s > 0; s >>= 1) {
        if (tid < s)
            for (int k = 0; k < K; k++) sh[k * ICM_RED + tid] += sh[k * ICM_RED + tid + s];
        __syncthreads();
    }
}

// ---- ICM kernels

// valid, the action and its one-hot; keepw = valid and kept (count = their number, exact in float).
__global__ void icm_prep(float* valid, int* act, float* oh, float* keepw, const float* actions,
        const precision_t* terminals, int n, int T, int A, float keep, const int* step, long gbase, float* count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int a = (int)actions[i];
    bool ok = a >= 0 && a < A;
    float v = (ok && icm_valid(terminals, i, T) > 0.f) ? 1.f : 0.f;
    act[i] = ok ? a : 0;
    valid[i] = v;
    for (int j = 0; j < A; j++) oh[(long)i * A + j] = j == a ? 1.f : 0.f;
    float k = (v > 0.f && icm_kept(keep, *step, gbase + i)) ? 1.f : 0.f;
    keepw[i] = k;
    if (k > 0.f) atomicAdd(count, 1.f);
}

// Pass 1, one warp per transition: the forward error L_F credited to the action.
__global__ void icm_score(const float* fp, const float* phi, const float* valid, float* err_all, float* valid_all,
        long gbase, int n, int F) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (w >= n) return;
    float sq = 0.f;
    for (int j = lane; j < F; j += 32) {
        float d = fp[(long)w * F + j] - phi[(long)(w + 1) * F + j];
        sq += d * d;
    }
    sq = icm_warp_sum(sq);
    if (lane == 0) {
        float v = valid[w];
        err_all[gbase + w] = v > 0.f ? 0.5f * sq : 0.f;
        valid_all[gbase + w] = v;
    }
}

// Pass 2, one warp per transition: both losses' gradients (mean over the step's kept transitions); the inverse
// cross-entropy and L_F of every valid transition for the log and the test.
__global__ void icm_loss(const float* logits, const int* act, const float* fp, const float* phi, const float* valid,
        const float* keepw, const float* count, float* dlogits, float* dfp, float* inv_all, float* lf,
        long gbase, int n, int A, int F, float beta) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (w >= n) return;
    float k = keepw[w] / fmaxf(*count, 1.f), v = valid[w];
    const float* lg = logits + (long)w * A;
    float mx = -INFINITY;
    for (int j = lane; j < A; j += 32) mx = fmaxf(mx, lg[j]);
    mx = icm_warp_max(mx);
    float se = 0.f;
    for (int j = lane; j < A; j += 32) se += expf(lg[j] - mx);
    float lse = mx + logf(icm_warp_sum(se));
    int a = act[w];
    for (int j = lane; j < A; j += 32)
        dlogits[(long)w * A + j] = k * (1.f - beta) * (expf(lg[j] - lse) - (j == a ? 1.f : 0.f));
    float sq = 0.f;
    for (int j = lane; j < F; j += 32) {
        float d = fp[(long)w * F + j] - phi[(long)(w + 1) * F + j];
        sq += d * d;
        dfp[(long)w * F + j] = k * beta * d;
    }
    sq = icm_warp_sum(sq);
    if (lane == 0) {
        inv_all[gbase + w] = v > 0.f ? lse - lg[a] : 0.f;
        lf[w] = v > 0.f ? 0.5f * sq : 0.f;
    }
}

// The forward loss's gradient on its target phi(s'): dPhi[t + 1] -= dFp[t].
__global__ void icm_target_grad(float* dphi_next, const float* dfp, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n) dphi_next[i] -= dfp[i];
}

// ---- RND kernels

#define RND_SLICES 16  // row slices of the input statistics (float partial sums, then a fixed-order double sum)

// The statistics' shift for this rollout: the running mean, or the first state before there is one (shifted sums
// keep a feature with a large mean and a small spread exact).
__global__ void rnd_set_shift(float* shift, const float* x, const double* mean, const double* count, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) shift[d] = *count > 0 ? (float)mean[d] : x[d];
}
// Sums of (x - shift) and its square over one slice of the n states (thread per feature, grid.y = slice).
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
// Merge the rollout's n states into the running mean / variance (pooled moments), clear the sums, and refresh the
// float whitening (mean, 1 / std).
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

// One warp per state: e(s) = mean_j (p_j - g_j)^2.
__global__ void rnd_state_err(const float* pout, const float* tout, float* err, int n, int F) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (w >= n) return;
    float sq = 0.f;
    for (int j = lane; j < F; j += 32) {
        float d = pout[(long)w * F + j] - tout[(long)w * F + j];
        sq += d * d;
    }
    sq = icm_warp_sum(sq);
    if (lane == 0) err[w] = sq / F;
}

// Pass 1: each state's error, and e(s_{t+1}) credited to the action at t.
__global__ void rnd_credit(const precision_t* terminals, const float* err, float* err_all, float* valid_all,
        float* state_err_all, long gbase, int n, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = icm_valid(terminals, i, T);
    state_err_all[gbase + i] = err[i];
    valid_all[gbase + i] = v;
    err_all[gbase + i] = v > 0.f ? err[i + 1] : 0.f;
}

// Pass 2: which states the predictor trains on (count = their number).
__global__ void rnd_keep(float* keepw, int n, float keep, const int* step, long gbase, float* count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float k = icm_kept(keep, *step, gbase + i) ? 1.f : 0.f;
    keepw[i] = k;
    if (k > 0.f) atomicAdd(count, 1.f);
}
// d mean_kept(e) / d p.
__global__ void rnd_grad(const float* pout, const float* tout, const float* keepw, const float* count, float* dpout,
        long n, int F) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    dpout[i] = keepw[i / F] / fmaxf(*count, 1.f) * 2.f / F * (pout[i] - tout[i]);
}

// ---- Rewards and logs (whole rollout)

// Discounted intrinsic return per row, continuing from the last rollout of this slot (RND's reward forward filter).
__global__ void icm_filter(const float* err_all, float* filt, float* ret_all, int rows, int T, float gamma) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float f = filt[r];
    for (int t = 0; t < T; t++) {
        f = f * gamma + err_all[(long)r * T + t];
        ret_all[(long)r * T + t] = f;
    }
    filt[r] = f;
}
// Merge this rollout's filtered returns into the running count / mean / variance.
__global__ void icm_norm_merge(const float* ret_all, long n, double* norm) {
    __shared__ double sh[2 * ICM_RED];
    int tid = threadIdx.x;
    double s = 0, q = 0;
    for (long i = tid; i < n; i += ICM_RED) {
        double v = ret_all[i];
        s += v; q += v * v;
    }
    sh[tid] = s; sh[ICM_RED + tid] = q;
    icm_tree(sh, 2, tid);
    if (tid == 0) {
        double m = sh[0] / n, vb = fmax(sh[ICM_RED] / n - m * m, 0.0), c = norm[0], tot = c + n, delta = m - norm[1];
        norm[1] += delta * n / tot;
        norm[2] = (norm[2] * c + vb * n + delta * delta * c * n / tot) / tot;
        norm[0] = tot;
    }
}
__global__ void icm_reward(precision_t* rewards_int, const float* err_all, const float* valid_all, const double* norm,
        long n, float scale, int normalize, float clip) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n || valid_all[i] <= 0.f) return;
    float r = scale * err_all[i];
    if (normalize) r = (float)(r / sqrt(fmax(norm[2], 1e-8)));
    if (clip > 0.f) r = fminf(r, clip);
    rewards_int[i + 1] = from_float(r);
}
// The largest credited error and filtered return since the last log (max is order-free, so reproducible).
__global__ void icm_max_log(const float* err_all, const float* ret_all, long n, int normalize, double* log_acc) {
    __shared__ float sh[2 * ICM_RED];
    int tid = threadIdx.x;
    float a = 0.f, b = 0.f;
    for (long i = tid; i < n; i += ICM_RED) {
        a = fmaxf(a, err_all[i]);
        if (normalize) b = fmaxf(b, ret_all[i]);
    }
    sh[tid] = a; sh[ICM_RED + tid] = b;
    __syncthreads();
    for (int s = ICM_RED / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh[tid] = fmaxf(sh[tid], sh[tid + s]);
            sh[ICM_RED + tid] = fmaxf(sh[ICM_RED + tid], sh[ICM_RED + tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        log_acc[ICM_L_MAX_ERR] = fmax(log_acc[ICM_L_MAX_ERR], (double)sh[0]);
        log_acc[ICM_L_MAX_RET] = fmax(log_acc[ICM_L_MAX_RET], (double)sh[ICM_RED]);
    }
}
__global__ void icm_epoch_log(const float* err_all, const float* valid_all, const float* inv_all,
        const float* state_err_all, const precision_t* rewards_int, long n, double* log_acc) {
    __shared__ double sh[5 * ICM_RED];
    int tid = threadIdx.x;
    double a[5] = {0, 0, 0, 0, 0};
    for (long i = tid; i < n; i += ICM_RED) {
        a[0] += valid_all[i]; a[1] += err_all[i]; a[2] += inv_all[i];
        a[3] += to_float(rewards_int[i]); a[4] += state_err_all[i];
    }
    for (int k = 0; k < 5; k++) sh[k * ICM_RED + tid] = a[k];
    icm_tree(sh, 5, tid);
    if (tid == 0) {
        log_acc[ICM_L_COUNT] += sh[0]; log_acc[ICM_L_ERR] += sh[ICM_RED]; log_acc[ICM_L_INV] += sh[2 * ICM_RED];
        log_acc[ICM_L_REWARD] += sh[3 * ICM_RED]; log_acc[ICM_L_STATE_ERR] += sh[4 * ICM_RED];
        log_acc[ICM_L_STATES] += n;
    }
}

// ---- Intrinsic value head

// One warp per row: V_int = w . h + b.
__global__ void icm_vh_forward(const precision_t* h, const float* p, precision_t* v, int n, int H) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (w >= n) return;
    float s = 0.f;
    for (int j = lane; j < H; j += 32) s += to_float(h[(long)w * H + j]) * p[j];
    s = icm_warp_sum(s);
    if (lane == 0) v[w] = from_float(s + p[H]);
}
// dLoss/dV_int (pad rows weigh 0, as in ppo_loss_compute), and the intrinsic advantage added to the PPO advantage.
__global__ void icm_vh_loss(const precision_t* vp, const precision_t* ret, const precision_t* adv_int,
        precision_t* adv, float* g, int n, int real, float vf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float wgt = i < real ? 1.f / real : 0.f;
    g[i] = wgt * vf * (to_float(vp[i]) - to_float(ret[i]));
    adv[i] = from_float(to_float(adv[i]) + to_float(adv_int[i]));
}
// The bias gradient and the value loss for the log.
__global__ void icm_vh_reduce(const float* g, const precision_t* vp, const precision_t* ret, int n, int real,
        float* bgrad, double* log_acc) {
    __shared__ double sh[2 * ICM_RED];
    int tid = threadIdx.x;
    double s = 0, l = 0;
    for (int i = tid; i < n; i += ICM_RED) {
        s += g[i];
        if (i < real) {
            double d = to_float(vp[i]) - to_float(ret[i]);
            l += 0.5 * d * d;
        }
    }
    sh[tid] = s; sh[ICM_RED + tid] = l;
    icm_tree(sh, 2, tid);
    if (tid == 0) {
        *bgrad = (float)sh[0];
        log_acc[ICM_L_VLOSS] += sh[ICM_RED] / fmax((double)real, 1.0);
        log_acc[ICM_L_VCOUNT] += 1;
    }
}
// One thread per trunk feature: dw_j = sum_i g_i h_ij (rows in order).
__global__ void icm_vh_wgrad(const float* g, const precision_t* h, float* wgrad, int n, int H) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    float s = 0.f;
    for (int i = 0; i < n; i++) s += g[i] * to_float(h[(long)i * H + j]);
    wgrad[j] = s;
}

__global__ void icm_step_inc(int* step) { (*step)++; }

// Global gradient-norm clip (as tf.clip_by_global_norm): squared sums per block, then one fixed-order total.
__global__ void icm_gnorm_partial(const float* g, long n, float* part) {
    __shared__ double sh[ICM_RED];
    int tid = threadIdx.x;
    double q = 0;
    for (long i = (long)blockIdx.x * ICM_RED + tid; i < n; i += (long)ICM_GBLOCKS * ICM_RED) q += (double)g[i] * g[i];
    sh[tid] = q;
    icm_tree(sh, 1, tid);
    if (tid == 0) part[blockIdx.x] = (float)sh[0];
}
__global__ void icm_gnorm_scale(const float* part, float clip, float* scale, double* log_acc) {
    __shared__ double sh[ICM_RED];
    int tid = threadIdx.x;
    sh[tid] = tid < ICM_GBLOCKS ? part[tid] : 0.0;
    icm_tree(sh, 1, tid);
    if (tid == 0) {
        double norm = sqrt(sh[0]);
        *scale = norm > clip ? (float)(clip / norm) : 1.f;
        log_acc[ICM_L_GNORM] += norm; log_acc[ICM_L_GSTEPS] += 1; log_acc[ICM_L_GCLIPPED] += norm > clip;
    }
}

// gscale: the gradient's clip scale, or NULL.
__global__ void icm_adam(float* p, const float* g, float* m, float* v, long n, float lr, const int* step,
        const float* gscale) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float t = (float)*step, gi = gscale ? g[i] * *gscale : g[i];
    float mi = m[i] = b1 * m[i] + (1.f - b1) * gi;
    float vi = v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
    p[i] -= lr * (mi / (1.f - powf(b1, t))) / (sqrtf(vi / (1.f - powf(b2, t))) + eps);
}

static unsigned icm_grid(long n) { return (unsigned)((n + BLOCK_SIZE - 1) / BLOCK_SIZE); }

// Row-major fp32 GEMMs on the stream's cuBLAS handle (TF32 tensor cores; the gradient test uses plain fp32).
static cublasComputeType_t icm_compute = CUBLAS_COMPUTE_32F_FAST_TF32;
// C[M,N] = A[M,K] B[K,N] + beta C
static void icm_mm(cudaStream_t s, const float* A, const float* B, float* C, int M, int K, int N, float beta) {
    float alpha = 1.f;
    cublasGemmEx(cublas_handle(s), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F, N,
        A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N, icm_compute, CUBLAS_GEMM_DEFAULT);
}
// C[K,N] = A[M,K]^T B[M,N] + beta C  (weight gradients)
static void icm_mm_tn(cudaStream_t s, const float* A, const float* B, float* C, int M, int K, int N, float beta) {
    float alpha = 1.f;
    cublasGemmEx(cublas_handle(s), CUBLAS_OP_N, CUBLAS_OP_T, N, K, M, &alpha, B, CUDA_R_32F, N,
        A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N, icm_compute, CUBLAS_GEMM_DEFAULT);
}
// C[M,K] = A[M,N] B[K,N]^T + beta C  (input gradients)
static void icm_mm_nt(cudaStream_t s, const float* A, const float* B, float* C, int M, int N, int K, float beta) {
    float alpha = 1.f;
    cublasGemmEx(cublas_handle(s), CUBLAS_OP_T, CUBLAS_OP_N, K, M, N, &alpha, B, CUDA_R_32F, N,
        A, CUDA_R_32F, N, &beta, C, CUDA_R_32F, K, icm_compute, CUBLAS_GEMM_DEFAULT);
}
// db[N] = column sums of dy[M,N]
static void icm_bias_grad(Icm* c, cudaStream_t s, const float* dy, float* db, int M, int N) {
    float alpha = 1.f, beta = 0.f;
    cublasSgemv(cublas_handle(s), CUBLAS_OP_N, N, M, &alpha, dy, N, c->ones, 1, &beta, db, 1);
}

static void* icm_alloc_bytes(long bytes) {
    void* p = NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        fprintf(stderr, "train.icm: out of GPU memory (%ld bytes)\n", bytes);
        exit(1);
    }
    cudaMemset(p, 0, bytes);
    return p;
}
static float* icm_alloc(long n) { return (float*)icm_alloc_bytes(n * sizeof(float)); }

static void icm_fail(const char* msg) {
    fprintf(stderr, "train.icm: %s\n", msg);
    exit(1);
}

// rows: the learner's rows; rows_cap: its rollout rows with pad; mb_elems: a PPO minibatch's rows x horizon;
// trunk: the width of the policy trunk's output (the decoder's input).
static Icm* icm_create(Hypers* h, int obs_size, int num_actions, unsigned seed, long mb_elems, int rows, int rows_cap,
        int trunk) {
    if (h->icm != ICM_METHOD_ICM && h->icm != ICM_METHOD_RND) icm_fail("use 0 (off), 1 (ICM) or 2 (RND)");
    if (!(std::isfinite(h->icm_scale) && h->icm_scale > 0)) icm_fail("icm_scale must be a positive number");
    if (!(h->icm_beta >= 0 && h->icm_beta <= 1)) icm_fail("icm_beta must be in [0, 1]");
    if (!(std::isfinite(h->icm_lr) && h->icm_lr > 0)) icm_fail("icm_lr must be a positive number");
    if (!(h->icm_gamma >= 0 && h->icm_gamma <= 1)) icm_fail("icm_gamma must be in [0, 1] (0 = train.gamma)");
    if (!(std::isfinite(h->icm_grad_clip) && h->icm_grad_clip >= 0)) icm_fail("icm_grad_clip must be >= 0 (0 = off)");
    if (!(std::isfinite(h->icm_reward_clip) && h->icm_reward_clip >= 0)) icm_fail("icm_reward_clip must be >= 0 (0 = off)");
    if (!(h->icm_keep > 0 && h->icm_keep <= 1)) icm_fail("icm_keep must be in (0, 1]");
    if (h->icm_hidden <= 0 || h->icm_features <= 0 || h->icm_rows <= 0 || h->horizon <= 1)
        icm_fail("icm_hidden, icm_features and icm_rows must be positive and horizon > 1");
    Icm* c = (Icm*)calloc(1, sizeof(Icm));
    c->method = h->icm; c->episodic = h->icm_episodic; c->normalize = h->icm_normalize;
    c->D = custom_icm_input_size(obs_size);
    c->H = h->icm_hidden; c->F = h->icm_features; c->A = num_actions; c->T = h->horizon;
    c->R = h->icm_rows < rows ? h->icm_rows : rows;
    c->rows = rows; c->rows_cap = rows_cap; c->trunk = trunk; c->mb_elems = mb_elems;
    c->scale = h->icm_scale; c->beta = h->icm_beta; c->lr = h->icm_lr;
    c->gamma = h->icm_gamma > 0 ? h->icm_gamma : h->gamma;
    c->grad_clip = h->icm_grad_clip; c->reward_clip = h->icm_reward_clip;
    c->lambda = h->gae_lambda; c->keep = h->icm_keep; c->vf_coef = h->vf_coef;
    int D = c->D, H = c->H, F = c->F, A = c->A;
    long N = (long)c->R * c->T, NR = (long)rows_cap * c->T;
    std::mt19937 rng(seed);
    // Weights uniform in +-k/sqrt(fan_in) (fan_in = all of the layer's inputs), biases 0.
    auto init = [&](std::vector<float>& host, long off, long count, long fan_in, float k) {
        std::uniform_real_distribution<float> u(-k / sqrtf((float)fan_in), k / sqrtf((float)fan_in));
        for (long j = 0; j < count; j++) host[off + j] = u(rng);
    };
    // ICM as Pathak et al.'s code: Glorot uniform encoder (their conv2d), and heads whose every output unit's weights
    // (over all of the layer's input blocks) are normal with L2 norm 0.01 (normalized_columns_initializer(0.01)).
    auto glorot = [&](std::vector<float>& host, long off, long fan_in, long fan_out) {
        float bound = sqrtf(6.f / (float)(fan_in + fan_out));
        std::uniform_real_distribution<float> u(-bound, bound);
        for (long j = 0; j < fan_in * fan_out; j++) host[off + j] = u(rng);
    };
    auto columns = [&](std::vector<float>& host, std::vector<std::pair<long, long>> blocks, long out, float norm) {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<double> sq(out, 0.0);
        for (auto& b : blocks) for (long r = 0; r < b.second; r++) for (long j = 0; j < out; j++) {
            float v = nd(rng);
            host[b.first + r * out + j] = v; sq[j] += (double)v * v;
        }
        for (auto& b : blocks) for (long r = 0; r < b.second; r++) for (long j = 0; j < out; j++)
            host[b.first + r * out + j] *= (float)(norm / sqrt(sq[j]));
    };
    long o = 0;
    auto take = [&](long k) { long r = o; o += k; return r; };
    std::vector<float> host;
    if (c->method == ICM_METHOD_ICM) {
        c->oW1 = take((long)D * H); c->ob1 = take(H); c->oW2 = take((long)H * F); c->ob2 = take(F);
        c->oWia = take((long)F * H); c->oWib = take((long)F * H); c->obi1 = take(H);
        c->oWi2 = take((long)H * A); c->obi2 = take(A);
        c->oWfa = take((long)F * H); c->oWfb = take((long)A * H); c->obf1 = take(H);
        c->oWf2 = take((long)H * F); c->obf2 = take(F);
        host.assign(o, 0.f);
        glorot(host, c->oW1, D, H); glorot(host, c->oW2, H, F);
        columns(host, {{c->oWia, F}, {c->oWib, F}}, H, 0.01f); columns(host, {{c->oWi2, H}}, A, 0.01f);
        columns(host, {{c->oWfa, F}, {c->oWfb, A}}, H, 0.01f); columns(host, {{c->oWf2, H}}, F, 0.01f);
        c->H1 = icm_alloc(N * H); c->Phi = icm_alloc((N + 1) * F);
        c->G1 = icm_alloc(N * H); c->Logits = icm_alloc(N * A); c->K1 = icm_alloc(N * H); c->Fp = icm_alloc(N * F);
        c->OH = icm_alloc(N * A);
        c->dH1 = icm_alloc(N * H); c->dPhi = icm_alloc((N + 1) * F); c->dG1 = icm_alloc(N * H);
        c->dLogits = icm_alloc(N * A); c->dK1 = icm_alloc(N * H); c->dFp = icm_alloc(N * F);
        c->act = (int*)icm_alloc_bytes(N * sizeof(int));
    } else {
        // The target: variance-preserving weights (uniform +-sqrt(3 / fan_in)), so its outputs vary about as much as
        // its whitened inputs. The predictor: the default +-1/sqrt(fan_in).
        long t = 0;
        c->oV1 = t; t += (long)D * H; c->oc1 = t; t += H; c->oV2 = t; t += (long)H * F; c->oc2 = t; t += F;
        std::vector<float> th(t, 0.f);
        init(th, c->oV1, (long)D * H, D, sqrtf(3.f)); init(th, c->oV2, (long)H * F, H, sqrtf(3.f));
        c->target = icm_alloc(t);
        cudaMemcpy(c->target, th.data(), t * sizeof(float), cudaMemcpyHostToDevice);
        c->oU1 = take((long)D * H); c->od1 = take(H); c->oU2 = take((long)H * H); c->od2 = take(H);
        c->oU3 = take((long)H * F); c->od3 = take(F);
        host.assign(o, 0.f);
        init(host, c->oU1, (long)D * H, D, 1.f); init(host, c->oU2, (long)H * H, H, 1.f);
        init(host, c->oU3, (long)H * F, H, 1.f);
        c->T1 = icm_alloc(N * H); c->Tout = icm_alloc(N * F); c->P1 = icm_alloc(N * H); c->P2 = icm_alloc(N * H);
        c->Pout = icm_alloc(N * F); c->err = icm_alloc(N); c->dPout = icm_alloc(N * F);
        c->dP2 = icm_alloc(N * H); c->dP1 = icm_alloc(N * H);
        c->obs_mean = (double*)icm_alloc_bytes(D * sizeof(double));
        c->obs_var = (double*)icm_alloc_bytes(D * sizeof(double));
        c->obs_sum = (double*)icm_alloc_bytes(D * sizeof(double));
        c->obs_sq = (double*)icm_alloc_bytes(D * sizeof(double));
        c->obs_count = (double*)icm_alloc_bytes(sizeof(double));
        c->wmean = icm_alloc(D); c->winv = icm_alloc(D); c->shift = icm_alloc(D);
        c->part_s = icm_alloc((long)RND_SLICES * D); c->part_q = icm_alloc((long)RND_SLICES * D);
        std::vector<float> ones_d(D, 1.f);  // identity whitening until the first merge (training always merges first)
        cudaMemcpy(c->winv, ones_d.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    }
    c->nparams = o;
    c->params = icm_alloc(o); c->grads = icm_alloc(o); c->adam_m = icm_alloc(o); c->adam_v = icm_alloc(o);
    cudaMemcpy(c->params, host.data(), o * sizeof(float), cudaMemcpyHostToDevice);
    c->step = (int*)icm_alloc_bytes(sizeof(int));
    c->gpart = icm_alloc(ICM_GBLOCKS); c->gscale = icm_alloc(1);
    c->X = icm_alloc(N * D); c->valid = icm_alloc(N); c->keepw = icm_alloc(N); c->ones = icm_alloc(N);
    c->lf = icm_alloc(N); c->count = icm_alloc(1);
    std::vector<float> ones(N, 1.f);
    cudaMemcpy(c->ones, ones.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    c->err_all = icm_alloc(NR); c->valid_all = icm_alloc(NR); c->inv_all = icm_alloc(NR);
    c->state_err_all = icm_alloc(NR); c->ret_all = icm_alloc(NR);
    c->rewards_int = (precision_t*)icm_alloc_bytes(NR * sizeof(precision_t));
    c->filt = icm_alloc(2L * rows_cap);
    c->norm = (double*)icm_alloc_bytes(3 * sizeof(double));
    c->log_acc = (double*)icm_alloc_bytes(ICM_L_SLOTS * sizeof(double));
    // The intrinsic value head starts at 0.
    c->vh_params = icm_alloc(trunk + 1); c->vh_grads = icm_alloc(trunk + 1);
    c->vh_m = icm_alloc(trunk + 1); c->vh_v = icm_alloc(trunk + 1);
    c->vh_step = (int*)icm_alloc_bytes(sizeof(int));
    c->v_pred = (precision_t*)icm_alloc_bytes(mb_elems * sizeof(precision_t));
    c->v_ret = (precision_t*)icm_alloc_bytes(mb_elems * sizeof(precision_t));
    c->v_adv = (precision_t*)icm_alloc_bytes(mb_elems * sizeof(precision_t));
    c->zero_dones = (precision_t*)icm_alloc_bytes(mb_elems * sizeof(precision_t));  // all-zero bits = 0
    c->v_g = icm_alloc(mb_elems);
    if (c->method == ICM_METHOD_ICM)
        fprintf(stderr, "[icm] ICM: %d inputs -> %d -> %d features, %d actions, %ld parameters; ", D, H, F, A, o);
    else
        fprintf(stderr, "[icm] RND: %d inputs -> %d -> %d target, predictor %d -> %d -> %d -> %d, %ld trained "
            "parameters; ", D, H, F, D, H, H, F, o);
    fprintf(stderr, "%d rows x %d per Adam step (lr %g, keep %g, grad clip %g), beta %g, scale %g, normalize %d, "
        "reward clip %g; intrinsic value head on the %d-wide trunk, gamma %g, episodic %d\n", c->R, c->T, c->lr, c->keep,
        c->grad_clip, c->beta, c->scale, c->normalize, c->reward_clip, trunk, c->gamma, c->episodic);
    return c;
}

// One Adam step of the module on c->grads, clipped to global norm icm_grad_clip first when it is set.
static void icm_module_step(Icm* c, cudaStream_t s) {
    const float* gscale = NULL;
    if (c->grad_clip > 0) {
        icm_gnorm_partial<<<ICM_GBLOCKS, ICM_RED, 0, s>>>(c->grads, c->nparams, c->gpart);
        icm_gnorm_scale<<<1, ICM_RED, 0, s>>>(c->gpart, c->grad_clip, c->gscale, c->log_acc);
        gscale = c->gscale;
    }
    icm_step_inc<<<1, 1, 0, s>>>(c->step);
    icm_adam<<<icm_grid(c->nparams), BLOCK_SIZE, 0, s>>>(c->params, c->grads, c->adam_m, c->adam_v,
        c->nparams, c->lr, c->step, gscale);
}

// ---- ICM forward pieces (n transitions of the step's scratch)
static void icm_encode(Icm* c, int n, cudaStream_t s) {
    const float* P = c->params;
    int D = c->D, H = c->H, F = c->F;
    icm_mm(s, c->X, P + c->oW1, c->H1, n, D, H, 0.f);
    icm_bias_act<<<icm_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->H1, P + c->ob1, (long)n * H, H, 1);
    icm_mm(s, c->H1, P + c->oW2, c->Phi, n, H, F, 0.f);
    icm_bias_act<<<icm_grid((long)n * F), BLOCK_SIZE, 0, s>>>(c->Phi, P + c->ob2, (long)n * F, F, 1);
    cudaMemsetAsync(c->Phi + (long)n * F, 0, F * sizeof(float), s);  // after the last row (its transition is masked)
}
static void icm_forward_model(Icm* c, int n, cudaStream_t s) {
    const float* P = c->params;
    int H = c->H, F = c->F, A = c->A;
    icm_mm(s, c->Phi, P + c->oWfa, c->K1, n, F, H, 0.f);
    icm_mm(s, c->OH, P + c->oWfb, c->K1, n, A, H, 1.f);
    icm_bias_act<<<icm_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->K1, P + c->obf1, (long)n * H, H, ICM_RELU);
    icm_mm(s, c->K1, P + c->oWf2, c->Fp, n, H, F, 0.f);
    icm_bias_act<<<icm_grid((long)n * F), BLOCK_SIZE, 0, s>>>(c->Fp, P + c->obf2, (long)n * F, F, 0);
}
static void icm_inverse_model(Icm* c, int n, cudaStream_t s) {
    const float* P = c->params;
    int H = c->H, F = c->F, A = c->A;
    icm_mm(s, c->Phi, P + c->oWia, c->G1, n, F, H, 0.f);
    icm_mm(s, c->Phi + F, P + c->oWib, c->G1, n, F, H, 1.f);
    icm_bias_act<<<icm_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->G1, P + c->obi1, (long)n * H, H, ICM_RELU);
    icm_mm(s, c->G1, P + c->oWi2, c->Logits, n, H, A, 0.f);
    icm_bias_act<<<icm_grid((long)n * A), BLOCK_SIZE, 0, s>>>(c->Logits, P + c->obi2, (long)n * A, A, 0);
}

// Pass 1 (ICM): the forward errors of rc rows starting at rollout element gbase.
static void icm_score_chunk(Icm* c, const precision_t* obs, const float* actions, const precision_t* terminals,
        int rc, long gbase, cudaStream_t s) {
    int n = rc * c->T;
    custom_icm_features(c->X, obs, n, s);
    icm_prep<<<icm_grid(n), BLOCK_SIZE, 0, s>>>(c->valid, c->act, c->OH, c->keepw, actions, terminals, n, c->T, c->A,
        1.f, c->step, gbase, c->count);
    icm_encode(c, n, s);
    icm_forward_model(c, n, s);
    icm_score<<<icm_grid((long)n * 32), BLOCK_SIZE, 0, s>>>(c->Fp, c->Phi, c->valid, c->err_all, c->valid_all, gbase,
        n, c->F);
}

// Pass 2 (ICM): one Adam step on rc rows.
static void icm_train_chunk(Icm* c, const precision_t* obs, const float* actions, const precision_t* terminals,
        int rc, long gbase, cudaStream_t s) {
    int n = rc * c->T, D = c->D, H = c->H, F = c->F, A = c->A;
    float* P = c->params;
    float* G = c->grads;
    cudaMemsetAsync(c->count, 0, sizeof(float), s);
    custom_icm_features(c->X, obs, n, s);
    icm_prep<<<icm_grid(n), BLOCK_SIZE, 0, s>>>(c->valid, c->act, c->OH, c->keepw, actions, terminals, n, c->T, A,
        c->keep, c->step, gbase, c->count);
    icm_encode(c, n, s);
    icm_inverse_model(c, n, s);
    icm_forward_model(c, n, s);
    icm_loss<<<icm_grid((long)n * 32), BLOCK_SIZE, 0, s>>>(c->Logits, c->act, c->Fp, c->Phi, c->valid, c->keepw,
        c->count, c->dLogits, c->dFp, c->inv_all, c->lf, gbase, n, A, F, c->beta);
    // Backward: forward model.
    icm_bias_grad(c, s, c->dFp, G + c->obf2, n, F);
    icm_mm_tn(s, c->K1, c->dFp, G + c->oWf2, n, H, F, 0.f);
    icm_mm_nt(s, c->dFp, P + c->oWf2, c->dK1, n, F, H, 0.f);
    icm_act_back<<<icm_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->dK1, c->K1, (long)n * H, ICM_RELU);
    icm_bias_grad(c, s, c->dK1, G + c->obf1, n, H);
    icm_mm_tn(s, c->Phi, c->dK1, G + c->oWfa, n, F, H, 0.f);
    icm_mm_tn(s, c->OH, c->dK1, G + c->oWfb, n, A, H, 0.f);
    // Inverse model.
    icm_bias_grad(c, s, c->dLogits, G + c->obi2, n, A);
    icm_mm_tn(s, c->G1, c->dLogits, G + c->oWi2, n, H, A, 0.f);
    icm_mm_nt(s, c->dLogits, P + c->oWi2, c->dG1, n, A, H, 0.f);
    icm_act_back<<<icm_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->dG1, c->G1, (long)n * H, ICM_RELU);
    icm_bias_grad(c, s, c->dG1, G + c->obi1, n, H);
    icm_mm_tn(s, c->Phi, c->dG1, G + c->oWia, n, F, H, 0.f);
    icm_mm_tn(s, c->Phi + F, c->dG1, G + c->oWib, n, F, H, 0.f);
    // Encoder: phi(s_t) collects the forward and inverse input gradients, phi(s_t+1) the inverse input gradient and
    // the forward target's. The row after the last is dropped.
    cudaMemsetAsync(c->dPhi + (long)n * F, 0, F * sizeof(float), s);
    icm_mm_nt(s, c->dK1, P + c->oWfa, c->dPhi, n, H, F, 0.f);
    icm_mm_nt(s, c->dG1, P + c->oWia, c->dPhi, n, H, F, 1.f);
    icm_mm_nt(s, c->dG1, P + c->oWib, c->dPhi + F, n, H, F, 1.f);
    icm_target_grad<<<icm_grid((long)n * F), BLOCK_SIZE, 0, s>>>(c->dPhi + F, c->dFp, (long)n * F);
    icm_act_back<<<icm_grid((long)n * F), BLOCK_SIZE, 0, s>>>(c->dPhi, c->Phi, (long)n * F, ICM_ELU);
    icm_bias_grad(c, s, c->dPhi, G + c->ob2, n, F);
    icm_mm_tn(s, c->H1, c->dPhi, G + c->oW2, n, H, F, 0.f);
    icm_mm_nt(s, c->dPhi, P + c->oW2, c->dH1, n, F, H, 0.f);
    icm_act_back<<<icm_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->dH1, c->H1, (long)n * H, ICM_ELU);
    icm_bias_grad(c, s, c->dH1, G + c->ob1, n, H);
    icm_mm_tn(s, c->X, c->dH1, G + c->oW1, n, D, H, 0.f);
    icm_module_step(c, s);
}

// ---- RND pieces
static void rnd_inputs(Icm* c, const precision_t* obs, int n, cudaStream_t s) {
    custom_icm_features(c->X, obs, n, s);
    rnd_whiten<<<icm_grid((long)n * c->D), BLOCK_SIZE, 0, s>>>(c->X, c->wmean, c->winv, (long)n * c->D, c->D);
}
static void rnd_forward(Icm* c, int n, cudaStream_t s) {
    const float* P = c->params;
    const float* V = c->target;
    int D = c->D, H = c->H, F = c->F;
    icm_mm(s, c->X, V + c->oV1, c->T1, n, D, H, 0.f);
    icm_bias_act<<<icm_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->T1, V + c->oc1, (long)n * H, H, 1);
    icm_mm(s, c->T1, V + c->oV2, c->Tout, n, H, F, 0.f);
    icm_bias_act<<<icm_grid((long)n * F), BLOCK_SIZE, 0, s>>>(c->Tout, V + c->oc2, (long)n * F, F, 0);
    icm_mm(s, c->X, P + c->oU1, c->P1, n, D, H, 0.f);
    icm_bias_act<<<icm_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->P1, P + c->od1, (long)n * H, H, 1);
    icm_mm(s, c->P1, P + c->oU2, c->P2, n, H, H, 0.f);
    icm_bias_act<<<icm_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->P2, P + c->od2, (long)n * H, H, 1);
    icm_mm(s, c->P2, P + c->oU3, c->Pout, n, H, F, 0.f);
    icm_bias_act<<<icm_grid((long)n * F), BLOCK_SIZE, 0, s>>>(c->Pout, P + c->od3, (long)n * F, F, 0);
    rnd_state_err<<<icm_grid((long)n * 32), BLOCK_SIZE, 0, s>>>(c->Pout, c->Tout, c->err, n, F);
}
// Input statistics: add rc rows' features to the sums (all rows of the rollout, the first with first = true, then
// rnd_stats_merge).
static void rnd_stats_chunk(Icm* c, const precision_t* obs, int rc, bool first, cudaStream_t s) {
    int n = rc * c->T;
    custom_icm_features(c->X, obs, n, s);
    if (first) rnd_set_shift<<<icm_grid(c->D), BLOCK_SIZE, 0, s>>>(c->shift, c->X, c->obs_mean, c->obs_count, c->D);
    rnd_obs_partial<<<dim3(icm_grid(c->D), RND_SLICES), BLOCK_SIZE, 0, s>>>(c->X, c->shift, c->part_s, c->part_q, n,
        c->D);
    rnd_obs_reduce<<<icm_grid(c->D), BLOCK_SIZE, 0, s>>>(c->part_s, c->part_q, c->obs_sum, c->obs_sq, c->D);
}
static void rnd_stats_merge(Icm* c, long n, cudaStream_t s) {
    rnd_obs_merge<<<icm_grid(c->D), BLOCK_SIZE, 0, s>>>(c->obs_mean, c->obs_var, c->obs_count, c->obs_sum, c->obs_sq,
        c->shift, c->wmean, c->winv, (double)n, c->D);
    rnd_count_add<<<1, 1, 0, s>>>(c->obs_count, (double)n);
}
static void rnd_score_chunk(Icm* c, const precision_t* obs, const precision_t* terminals, int rc, long gbase,
        cudaStream_t s) {
    int n = rc * c->T;
    rnd_inputs(c, obs, n, s);
    rnd_forward(c, n, s);
    rnd_credit<<<icm_grid(n), BLOCK_SIZE, 0, s>>>(terminals, c->err, c->err_all, c->valid_all, c->state_err_all,
        gbase, n, c->T);
}
static void rnd_train_chunk(Icm* c, const precision_t* obs, int rc, long gbase, cudaStream_t s) {
    int n = rc * c->T, D = c->D, H = c->H, F = c->F;
    float* P = c->params;
    float* G = c->grads;
    cudaMemsetAsync(c->count, 0, sizeof(float), s);
    rnd_inputs(c, obs, n, s);
    rnd_forward(c, n, s);
    rnd_keep<<<icm_grid(n), BLOCK_SIZE, 0, s>>>(c->keepw, n, c->keep, c->step, gbase, c->count);
    rnd_grad<<<icm_grid((long)n * F), BLOCK_SIZE, 0, s>>>(c->Pout, c->Tout, c->keepw, c->count, c->dPout, (long)n * F, F);
    icm_bias_grad(c, s, c->dPout, G + c->od3, n, F);
    icm_mm_tn(s, c->P2, c->dPout, G + c->oU3, n, H, F, 0.f);
    icm_mm_nt(s, c->dPout, P + c->oU3, c->dP2, n, F, H, 0.f);
    icm_act_back<<<icm_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->dP2, c->P2, (long)n * H, ICM_ELU);
    icm_bias_grad(c, s, c->dP2, G + c->od2, n, H);
    icm_mm_tn(s, c->P1, c->dP2, G + c->oU2, n, H, H, 0.f);
    icm_mm_nt(s, c->dP2, P + c->oU2, c->dP1, n, H, H, 0.f);
    icm_act_back<<<icm_grid((long)n * H), BLOCK_SIZE, 0, s>>>(c->dP1, c->P1, (long)n * H, ICM_ELU);
    icm_bias_grad(c, s, c->dP1, G + c->od1, n, H);
    icm_mm_tn(s, c->X, c->dP1, G + c->oU1, n, D, H, 0.f);
    icm_module_step(c, s);
}

// The rollout's intrinsic rewards from its errors (async slot `slot` keeps its own reward forward filter).
static void icm_rewards(Icm* c, int slot, cudaStream_t s) {
    long n = (long)c->rows * c->T;
    if (c->normalize) {
        icm_filter<<<icm_grid(c->rows), BLOCK_SIZE, 0, s>>>(c->err_all, c->filt + (long)slot * c->rows_cap,
            c->ret_all, c->rows, c->T, c->gamma);
        icm_norm_merge<<<1, ICM_RED, 0, s>>>(c->ret_all, n, c->norm);
    }
    icm_reward<<<icm_grid(n), BLOCK_SIZE, 0, s>>>(c->rewards_int, c->err_all, c->valid_all, c->norm, n, c->scale,
        c->normalize, c->reward_clip);
}

// The learner's transposed rollout: (row, time) for observations, actions and terminals. Fills c->rewards_int.
static void icm_train_epoch(Icm* c, RolloutBuf* r, int rows, int slot, cudaStream_t s) {
    int obs_size = (int)r->observations.shape[2], num_atns = (int)r->actions.shape[2];
    assert(r->observations.shape[1] == c->T && num_atns == 1 && rows == c->rows &&
        r->observations.shape[0] == c->rows_cap && slot >= 0 && slot < 2 && "train.icm: unexpected rollout layout");
    long NR = (long)c->rows_cap * c->T, n = (long)rows * c->T;
    cudaMemsetAsync(c->rewards_int, 0, NR * sizeof(precision_t), s);
    float* zero[] = {c->err_all, c->valid_all, c->inv_all, c->state_err_all};
    for (float* z : zero) cudaMemsetAsync(z, 0, NR * sizeof(float), s);
    auto chunk = [&](int r0, int& rc) { rc = rows - r0 < c->R ? rows - r0 : c->R; return (long)r0 * c->T; };
    int rc;
    if (c->method == ICM_METHOD_RND) {
        for (int r0 = 0; r0 < rows; r0 += c->R) {
            long base = chunk(r0, rc);
            rnd_stats_chunk(c, r->observations.data + base * obs_size, rc, r0 == 0, s);
        }
        rnd_stats_merge(c, n, s);
    }
    for (int r0 = 0; r0 < rows; r0 += c->R) {
        long base = chunk(r0, rc);
        if (c->method == ICM_METHOD_ICM)
            icm_score_chunk(c, r->observations.data + base * obs_size, r->actions.data + base * num_atns,
                r->terminals.data + base, rc, base, s);
        else
            rnd_score_chunk(c, r->observations.data + base * obs_size, r->terminals.data + base, rc, base, s);
    }
    icm_rewards(c, slot, s);
    for (int r0 = 0; r0 < rows; r0 += c->R) {
        long base = chunk(r0, rc);
        if (c->method == ICM_METHOD_ICM)
            icm_train_chunk(c, r->observations.data + base * obs_size, r->actions.data + base * num_atns,
                r->terminals.data + base, rc, base, s);
        else
            rnd_train_chunk(c, r->observations.data + base * obs_size, rc, base, s);
    }
    icm_epoch_log<<<1, ICM_RED, 0, s>>>(c->err_all, c->valid_all, c->inv_all, c->state_err_all, c->rewards_int, n,
        c->log_acc);
    icm_max_log<<<1, ICM_RED, 0, s>>>(c->err_all, c->ret_all, n, c->normalize, c->log_acc);
}

// One PPO minibatch (rows dest_off.. of the rollout, Nmb x Tmb, the last `pad` rows weightless): the intrinsic value
// of each state from the trunk output h, GAE on the intrinsic rewards, the intrinsic advantage added to `advantages`,
// and the head's gradients. icm_value_trunk_grad / icm_value_step finish it after the PPO loss.
static void icm_value_advantage(Icm* c, const precision_t* h, const precision_t* terminals, const precision_t* imp,
        precision_t* advantages, int dest_off, int Nmb, int Tmb, int pad, float rho_clip, float c_clip,
        cudaStream_t s) {
    int n = Nmb * Tmb, real = (Nmb - pad) * Tmb;
    assert(n <= c->mb_elems && Tmb == c->T && dest_off + Nmb <= c->rows_cap && h != NULL &&
        "train.icm: unexpected minibatch");
    icm_vh_forward<<<icm_grid((long)n * 32), BLOCK_SIZE, 0, s>>>(h, c->vh_params, c->v_pred, n, c->trunk);
    const precision_t* dones = c->episodic ? terminals : c->zero_dones;
    puff_advantage<<<(Nmb + ICM_ADV_THREADS - 1) / ICM_ADV_THREADS, ICM_ADV_THREADS, 0, s>>>(
        c->v_pred, c->rewards_int + (long)dest_off * Tmb, dones, imp, c->v_adv, c->v_ret,
        c->gamma, c->lambda, rho_clip, c_clip, Nmb, Tmb);
    icm_vh_loss<<<icm_grid(n), BLOCK_SIZE, 0, s>>>(c->v_pred, c->v_ret, c->v_adv, advantages, c->v_g, n, real,
        c->vf_coef);
    icm_vh_reduce<<<1, ICM_RED, 0, s>>>(c->v_g, c->v_pred, c->v_ret, n, real, c->vh_grads + c->trunk, c->log_acc);
    icm_vh_wgrad<<<icm_grid(c->trunk), BLOCK_SIZE, 0, s>>>(c->v_g, h, c->vh_grads, n, c->trunk);
}
// After the policy's backward (which used the head's current w for the trunk gradient).
static void icm_value_step(Icm* c, cudaStream_t s) {
    icm_step_inc<<<1, 1, 0, s>>>(c->vh_step);
    icm_adam<<<icm_grid(c->trunk + 1), BLOCK_SIZE, 0, s>>>(c->vh_params, c->vh_grads, c->vh_m, c->vh_v,
        c->trunk + 1, c->lr, c->vh_step, NULL);
}

// Means since the last log, then reset; the first 20 logs and every 100th after (about a minute apart) also as an
// [icm] line on stderr.
static void icm_log(Icm* c, Dict* out, const char* prefix) {
    double h[ICM_L_SLOTS], norm[3];
    cudaMemcpy(h, c->log_acc, sizeof(h), cudaMemcpyDeviceToHost);
    cudaMemcpy(norm, c->norm, sizeof(norm), cudaMemcpyDeviceToHost);
    bool show = c->log_calls < 20 || c->log_calls % 100 == 0;
    c->log_calls++;
    if (show) fprintf(stderr, "[icm]%s%s", prefix[0] ? " " : "", prefix);
    auto put = [&](const char* name, double v) {
        char key[160];
        snprintf(key, sizeof(key), "%s%s%s", prefix, prefix[0] ? "/" : "", name);
        dict_set(out, key, v);
        if (show) fprintf(stderr, " %s=%.6g", name + 4, v);
    };
    double per = h[ICM_L_COUNT] > 0 ? 1.0 / h[ICM_L_COUNT] : 0.0;
    if (c->method == ICM_METHOD_ICM) {
        put("icm/inverse_loss", h[ICM_L_INV] * per);
        put("icm/forward_loss", h[ICM_L_ERR] * per);
    } else {
        put("icm/predictor_loss", h[ICM_L_STATES] > 0 ? h[ICM_L_STATE_ERR] / h[ICM_L_STATES] : 0.0);
        put("icm/novelty", h[ICM_L_ERR] * per);
    }
    put("icm/intrinsic_reward", h[ICM_L_REWARD] * per);
    put("icm/value_loss", h[ICM_L_VCOUNT] > 0 ? h[ICM_L_VLOSS] / h[ICM_L_VCOUNT] : 0.0);
    put("icm/max_error", h[ICM_L_MAX_ERR]);
    if (c->grad_clip > 0 && h[ICM_L_GSTEPS] > 0) {
        put("icm/grad_norm", h[ICM_L_GNORM] / h[ICM_L_GSTEPS]);
        put("icm/grad_clipped", h[ICM_L_GCLIPPED] / h[ICM_L_GSTEPS]);
    }
    if (c->normalize) {
        put("icm/normalizer", sqrt(norm[2]));
        put("icm/max_return", h[ICM_L_MAX_RET]);
    }
    if (show) fprintf(stderr, "\n");
    cudaMemset(c->log_acc, 0, ICM_L_SLOTS * sizeof(double));
}
