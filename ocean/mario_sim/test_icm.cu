// Tests for src/icm.cu (train.icm), in fp32 (precision_t = float):
//  1. ICM: every parameter block's gradient against central finite differences of its loss (plain fp32 GEMMs), with
//     resets, the horizon's last step and a partial step masked.
//  2. ICM over whole rollouts (60 rows, so the last step is partial and starts at row 48): both losses fall on a
//     learnable toy dynamics, and every intrinsic reward is icm_scale x the error of the action before it, only after
//     valid transitions.
//  3. icm_normalize = 1: the rewards equal a CPU recomputation (forward filter, pooled return variance).
//  4. RND: the predictor's gradient against finite differences (the input statistics stay fixed while training).
//  5. RND novelty: with both regions in the input statistics, training on one region makes the other's error grow
//     relative to it.
//  6. RND input statistics over two rollouts of 3 steps each (features with large means and tiny spreads) against
//     CPU doubles.
//  7. icm_grad_clip (the clip scale vs the gradient's norm), icm_reward_clip (rewards = min(scale x error, clip)) and
//     icm_gamma = 0 (= train.gamma).
//  8. The intrinsic value head on a minibatch with padding: V_int, the GAE (episodic and not), the advantage sum, and
//     the gradients, against a CPU recomputation.
// Build: nvcc -O2 -std=c++17 -arch=native ocean/mario_sim/test_icm.cu -lcublas -o build/test_icm
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>
#include "../../src/ini.h"

typedef float precision_t;
#define to_float(x) (x)
#define from_float(x) (x)
#define BLOCK_SIZE 256
#define PUF_MAX_DIMS 8
typedef struct { float* data; int64_t shape[PUF_MAX_DIMS]; } Float;
typedef struct { precision_t* data; int64_t shape[PUF_MAX_DIMS]; } Prec;
struct RolloutBuf { Prec observations; Float actions; Prec rewards; Prec terminals; };
struct Hypers {
    int horizon, icm;
    float icm_scale, icm_beta, icm_lr, icm_gamma, icm_keep, icm_grad_clip, icm_reward_clip;
    int icm_hidden, icm_features, icm_normalize, icm_rows, icm_episodic;
    float gamma, gae_lambda, vf_coef;
};
static cublasHandle_t g_handle;
static cublasHandle_t cublas_handle(cudaStream_t s) { cublasSetStream(g_handle, s); return g_handle; }
static int custom_icm_input_size(int obs_size) { return obs_size; }
__global__ void test_copy(float* x, const float* o, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n) x[i] = o[i];
}
static int g_obs = 0;
static void custom_icm_features(float* x, const precision_t* obs, int n, cudaStream_t s) {
    long total = (long)n * g_obs;
    test_copy<<<(unsigned)((total + 255) / 256), 256, 0, s>>>(x, obs, total);
}
// The trainer's puff_advantage (src/algo.cu) in plain form: GAE with V-trace clips, R/D at t + 1, last step 0.
__global__ void puff_advantage(const precision_t* values, const precision_t* rewards, const precision_t* dones,
        const precision_t* importance, precision_t* advantages, precision_t* returns, float gamma, float lambda,
        float rho_clip, float c_clip, int num_steps, int horizon) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_steps) return;
    long off = (long)row * horizon;
    float lastlam = 0.f;
    advantages[off + horizon - 1] = 0.f;
    returns[off + horizon - 1] = values[off + horizon - 1];
    for (int i = horizon - 2; i >= 0; i--) {
        float imp = importance ? importance[off + i] : 1.f;
        float nnt = 1.f - dones[off + i + 1];
        float delta = fminf(imp, rho_clip) * (rewards[off + i + 1] + gamma * values[off + i + 1] * nnt - values[off + i]);
        lastlam = delta + gamma * lambda * fminf(imp, c_clip) * lastlam * nnt;
        advantages[off + i] = lastlam;
        returns[off + i] = values[off + i] + lastlam;
    }
}
#include "../../src/icm.cu"

static float* dev(const std::vector<float>& h) {
    float* p; cudaMalloc((void**)&p, h.size() * sizeof(float));
    cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    return p;
}
static std::vector<float> host(const float* d, long n) {
    std::vector<float> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
    return h;
}
static Hypers hyp(int T, int method, int hidden, int features, int rows, float lr) {
    Hypers h;
    h.horizon = T; h.icm = method; h.icm_scale = 0.01f; h.icm_beta = 0.2f; h.icm_lr = lr; h.icm_gamma = 0.99f;
    h.icm_keep = 1.f; h.icm_hidden = hidden; h.icm_features = features; h.icm_normalize = 0; h.icm_rows = rows;
    h.icm_episodic = 1; h.gamma = 0.995f; h.gae_lambda = 0.95f; h.vf_coef = 1.5f;
    h.icm_grad_clip = 0.f; h.icm_reward_clip = 0.f;
    return h;
}
struct Block { const char* name; long off, count; };
// Central differences on 6 random entries of each block; returns the worst relative error.
template <class Loss>
static double fd_check(Icm* c, std::vector<Block> blocks, Loss loss, std::mt19937& rng, const char* tag) {
    loss();
    std::vector<float> grad = host(c->grads, c->nparams), p = host(c->params, c->nparams);
    double worst = 0;
    for (auto& b : blocks) {
        double bw = 0, bn = 0, bg = 0;
        for (int k = 0; k < 6; k++) {
            long i = b.off + (long)(rng() % b.count);
            const float eps = 1e-2f;
            float orig = p[i], v;
            v = orig + eps; cudaMemcpy(c->params + i, &v, sizeof(float), cudaMemcpyHostToDevice);
            double lp = loss();
            v = orig - eps; cudaMemcpy(c->params + i, &v, sizeof(float), cudaMemcpyHostToDevice);
            double lm = loss();
            cudaMemcpy(c->params + i, &orig, sizeof(float), cudaMemcpyHostToDevice);
            double num = (lp - lm) / (2 * eps), err = fabs(num - grad[i]) / fmax(1e-3, fabs(num) + fabs(grad[i]));
            if (err > bw) { bw = err; bn = num; bg = grad[i]; }
        }
        printf("  %s %-4s worst relative error %.2e (numeric %+.6f analytic %+.6f)\n", tag, b.name, bw, bn, bg);
        worst = fmax(worst, bw);
    }
    return worst;
}

static int icm_gradient_test() {
    const int OBS = 23, T = 6, R = 4, A = 5;
    g_obs = OBS;
    Hypers h = hyp(T, 1, 9, 7, R, 0.f);
    h.icm_lr = 1e-30f;  // effectively frozen (icm_create needs lr > 0)
    Icm* c = icm_create(&h, OBS, A, 12345, R * T, R, R, 8);
    std::mt19937 rng(7);
    {   // O(1) weights (the 0.01-norm head init is too small for finite differences), and the ReLU layers' units held
        // well away from their kinks (bias +3 or -3, small weights into them), so a difference never straddles one.
        std::uniform_real_distribution<float> u(-0.3f, 0.3f), w(-0.05f, 0.05f);
        std::vector<float> p(c->nparams);
        for (auto& v : p) v = u(rng);
        for (long i = c->oWia; i < c->obi1; i++) p[i] = w(rng);   // Wia, Wib
        for (long i = c->oWfa; i < c->obf1; i++) p[i] = w(rng);   // Wfa, Wfb
        for (int j = 0; j < c->H; j++) { p[c->obi1 + j] = j % 3 ? 3.f : -3.f; p[c->obf1 + j] = j % 3 ? 3.f : -3.f; }
        cudaMemcpy(c->params, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> obs(R * T * OBS), act(R * T), term(R * T, 0.f);
    for (auto& v : obs) v = nd(rng);
    for (auto& v : act) v = (float)(rng() % A);
    term[1 * T + 3] = 1.f; term[2 * T + 1] = 1.f;  // resets: transitions into them are masked
    float *d_obs = dev(obs), *d_act = dev(act), *d_term = dev(term);
    int bad = 0;
    for (int rc : {R, 3}) {  // a full and a partial step
        auto loss = [&]() {
            icm_train_chunk(c, d_obs, d_act, d_term, rc, 0, 0);
            int n = rc * T;
            std::vector<float> inv = host(c->inv_all, n), lf = host(c->lf, n), valid = host(c->valid, n);
            double s = 0, cnt = 0;
            for (int i = 0; i < n; i++) if (valid[i] > 0) { s += (1 - h.icm_beta) * inv[i] + h.icm_beta * lf[i]; cnt++; }
            return s / cnt;
        };
        std::vector<Block> blocks = {
            {"W1", c->oW1, c->ob1 - c->oW1}, {"b1", c->ob1, c->oW2 - c->ob1}, {"W2", c->oW2, c->ob2 - c->oW2},
            {"b2", c->ob2, c->oWia - c->ob2}, {"Wia", c->oWia, c->oWib - c->oWia}, {"Wib", c->oWib, c->obi1 - c->oWib},
            {"bi1", c->obi1, c->oWi2 - c->obi1}, {"Wi2", c->oWi2, c->obi2 - c->oWi2}, {"bi2", c->obi2, c->oWfa - c->obi2},
            {"Wfa", c->oWfa, c->oWfb - c->oWfa}, {"Wfb", c->oWfb, c->obf1 - c->oWfb}, {"bf1", c->obf1, c->oWf2 - c->obf1},
            {"Wf2", c->oWf2, c->obf2 - c->oWf2}, {"bf2", c->obf2, c->nparams - c->obf2}};
        char tag[32]; snprintf(tag, sizeof(tag), "icm rows %d", rc);
        if (fd_check(c, blocks, loss, rng, tag) > 2e-2) bad++;
    }
    printf("icm gradient test: %s\n", bad ? "FAIL" : "ok");
    return bad;
}

// Toy dynamics: s' = tanh(M s + U[a]), random resets.
struct Toy { std::vector<float> obs, act, term; };
static Toy toy_rollout(int ROWS, int T, int OBS, int A, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> M(OBS * OBS), U(A * OBS);
    for (auto& v : M) v = nd(rng) * 0.3f;
    for (auto& v : U) v = nd(rng);
    Toy t{std::vector<float>((long)ROWS * T * OBS), std::vector<float>(ROWS * T), std::vector<float>(ROWS * T, 0.f)};
    for (int r = 0; r < ROWS; r++) {
        std::vector<float> s(OBS);
        for (auto& v : s) v = nd(rng);
        for (int k = 0; k < T; k++) {
            int a = rng() % A;
            if (k > 0 && rng() % 50 == 0) { for (auto& v : s) v = nd(rng); t.term[r * T + k] = 1.f; }
            memcpy(&t.obs[((long)r * T + k) * OBS], s.data(), OBS * sizeof(float));
            t.act[r * T + k] = (float)a;
            std::vector<float> nx(OBS);
            for (int i = 0; i < OBS; i++) {
                float z = U[a * OBS + i];
                for (int j = 0; j < OBS; j++) z += M[i * OBS + j] * s[j];
                nx[i] = tanhf(z);
            }
            s = nx;
        }
    }
    return t;
}
static RolloutBuf rollout_buf(const Toy& t, int ROWS, int T, int OBS) {
    RolloutBuf rb;
    rb.observations = {dev(t.obs), {ROWS, T, OBS}};
    rb.actions = {dev(t.act), {ROWS, T, 1}};
    rb.terminals = {dev(t.term), {ROWS, T}};
    rb.rewards = {NULL, {ROWS, T}};
    return rb;
}
// Rewards only after valid transitions, each = icm_scale x the error of the action before it (normalize 0).
static int check_rewards(Icm* c, const Toy& t, int ROWS, int T, int* rewarded) {
    std::vector<float> rw = host(c->rewards_int, (long)ROWS * T), err = host(c->err_all, (long)ROWS * T);
    int bad = 0; *rewarded = 0;
    for (int r = 0; r < ROWS; r++) for (int k = 0; k < T; k++) {
        long j = (long)r * T + k;
        bool valid = k > 0 && t.term[j] == 0.f;
        float want = valid ? c->scale * err[j - 1] : 0.f;
        if (rw[j] != 0.f) (*rewarded)++;
        if (fabsf(rw[j] - want) > 1e-6f * fmaxf(1.f, fabsf(want)) || (valid && rw[j] <= 0.f)) bad++;
    }
    return bad;
}

static int icm_rollout_test() {
    const int OBS = 32, T = 64, ROWS = 60, A = 8;
    g_obs = OBS;
    icm_compute = CUBLAS_COMPUTE_32F_FAST_TF32;
    Hypers h = hyp(T, 1, 64, 32, 16, 1e-3f);
    Icm* c = icm_create(&h, OBS, A, 99, 16 * T, ROWS, ROWS, 8);
    Toy t = toy_rollout(ROWS, T, OBS, A, 3);
    RolloutBuf rb = rollout_buf(t, ROWS, T, OBS);
    double first[2] = {0, 0}, last[2] = {0, 0};
    int bad_rewards = 0, rewarded = 0;
    for (int epoch = 0; epoch < 300; epoch++) {
        cudaMemset(c->log_acc, 0, ICM_L_SLOTS * sizeof(double));
        icm_train_epoch(c, &rb, ROWS, 0, 0);
        double hs[ICM_L_SLOTS];
        cudaMemcpy(hs, c->log_acc, sizeof(hs), cudaMemcpyDeviceToHost);
        double inv = hs[ICM_L_INV] / hs[ICM_L_COUNT], fwd = hs[ICM_L_ERR] / hs[ICM_L_COUNT];
        if (epoch == 0) { first[0] = inv; first[1] = fwd; bad_rewards += check_rewards(c, t, ROWS, T, &rewarded); }
        last[0] = inv; last[1] = fwd;
        if (epoch % 100 == 0 || epoch == 299) printf("  epoch %3d inverse %.4f forward %.5f\n", epoch, inv, fwd);
    }
    bad_rewards += check_rewards(c, t, ROWS, T, &rewarded);
    bool ok = last[0] < 0.5 * first[0] && last[1] < 0.5 * first[1] && bad_rewards == 0 && rewarded > 0;
    printf("icm rollout test: inverse %.3f -> %.3f (chance %.3f), forward %.4f -> %.5f, %d rewarded steps, %d wrong: %s\n",
        first[0], last[0], log((double)A), first[1], last[1], rewarded, bad_rewards, ok ? "ok" : "FAIL");
    return !ok;
}

static int normalize_test() {
    const int OBS = 16, T = 32, ROWS = 20, A = 4;
    g_obs = OBS;
    Hypers h = hyp(T, 1, 32, 16, 8, 1e-3f);
    h.icm_normalize = 1; h.icm_gamma = 0.9f;
    Icm* c = icm_create(&h, OBS, A, 5, 8 * T, ROWS, ROWS, 8);
    Toy t = toy_rollout(ROWS, T, OBS, A, 9);
    RolloutBuf rb = rollout_buf(t, ROWS, T, OBS);
    std::vector<double> filt(ROWS, 0.0);
    double cnt = 0, mean = 0, var = 0, worst = 0;
    for (int epoch = 0; epoch < 5; epoch++) {
        icm_train_epoch(c, &rb, ROWS, 0, 0);
        std::vector<float> err = host(c->err_all, (long)ROWS * T), valid = host(c->valid_all, (long)ROWS * T);
        std::vector<float> rw = host(c->rewards_int, (long)ROWS * T);
        std::vector<double> ret((long)ROWS * T);
        for (int r = 0; r < ROWS; r++) for (int k = 0; k < T; k++) {
            filt[r] = filt[r] * h.icm_gamma + err[(long)r * T + k];
            ret[(long)r * T + k] = filt[r];
        }
        double n = (double)ROWS * T, s = 0, q = 0;
        for (double v : ret) { s += v; q += v * v; }
        double m = s / n, vb = fmax(q / n - m * m, 0.0), tot = cnt + n, delta = m - mean;
        mean += delta * n / tot;
        var = (var * cnt + vb * n + delta * delta * cnt * n / tot) / tot;
        cnt = tot;
        for (long j = 0; j + 1 < (long)ROWS * T; j++) {
            if (valid[j] <= 0.f) continue;
            double want = h.icm_scale * err[j] / sqrt(fmax(var, 1e-8));
            worst = fmax(worst, fabs(rw[j + 1] - want) / fmax(1e-9, fabs(want)));
        }
    }
    bool ok = worst < 1e-3;
    printf("normalize test: worst relative reward error %.2e: %s\n", worst, ok ? "ok" : "FAIL");
    return !ok;
}

static int rnd_gradient_test() {
    const int OBS = 23, T = 6, R = 4, A = 5;
    g_obs = OBS;
    icm_compute = CUBLAS_COMPUTE_32F;
    Hypers h = hyp(T, 2, 9, 7, R, 1e-30f);  // effectively frozen
    Icm* c = icm_create(&h, OBS, A, 4321, R * T, R, R, 8);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> obs(R * T * OBS);
    for (int i = 0; i < R * T; i++) for (int j = 0; j < OBS; j++) obs[(long)i * OBS + j] = 2.f + 3.f * nd(rng) + j;
    float* d_obs = dev(obs);
    rnd_stats_chunk(c, d_obs, R, true, 0);  // non-trivial whitening, fixed from here on
    rnd_stats_merge(c, (long)R * T, 0);
    int bad = 0;
    for (int rc : {R, 3}) {
        auto loss = [&]() {
            rnd_train_chunk(c, d_obs, rc, 0, 0);
            std::vector<float> e = host(c->err, (long)rc * T);
            double s = 0;
            for (float v : e) s += v;
            return s / e.size();
        };
        std::vector<Block> blocks = {
            {"U1", c->oU1, c->od1 - c->oU1}, {"d1", c->od1, c->oU2 - c->od1}, {"U2", c->oU2, c->od2 - c->oU2},
            {"d2", c->od2, c->oU3 - c->od2}, {"U3", c->oU3, c->od3 - c->oU3}, {"d3", c->od3, c->nparams - c->od3}};
        char tag[32]; snprintf(tag, sizeof(tag), "rnd rows %d", rc);
        if (fd_check(c, blocks, loss, rng, tag) > 2e-2) bad++;
    }
    printf("rnd gradient test: %s\n", bad ? "FAIL" : "ok");
    return bad;
}

static double mean_state_err(Icm* c, float* obs, float* term, int rows) {
    rnd_score_chunk(c, obs, term, rows, 0, 0);
    std::vector<float> e = host(c->state_err_all, (long)rows * c->T);
    double s = 0;
    for (float v : e) s += v;
    return s / e.size();
}
static int rnd_novelty_test() {
    const int OBS = 32, T = 64, ROWS = 16, A = 8;
    g_obs = OBS;
    icm_compute = CUBLAS_COMPUTE_32F_FAST_TF32;
    Hypers h = hyp(T, 2, 64, 32, ROWS, 1e-3f);
    Icm* c = icm_create(&h, OBS, A, 77, ROWS * T, ROWS, ROWS, 8);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> seen((long)ROWS * T * OBS), unseen((long)ROWS * T * OBS), term(ROWS * T, 0.f);
    for (long i = 0; i < (long)ROWS * T * OBS; i++) { seen[i] = 1.5f + nd(rng); unseen[i] = -1.5f + nd(rng); }
    float *d_seen = dev(seen), *d_unseen = dev(unseen), *d_term = dev(term);
    rnd_stats_chunk(c, d_seen, ROWS, true, 0);  // both regions in the input statistics (same scale after whitening)
    rnd_stats_chunk(c, d_unseen, ROWS, false, 0);
    rnd_stats_merge(c, 2L * ROWS * T, 0);
    double s0 = mean_state_err(c, d_seen, d_term, ROWS), u0 = mean_state_err(c, d_unseen, d_term, ROWS);
    for (int epoch = 0; epoch < 400; epoch++) rnd_train_chunk(c, d_seen, ROWS, 0, 0);
    double s1 = mean_state_err(c, d_seen, d_term, ROWS), u1 = mean_state_err(c, d_unseen, d_term, ROWS);
    bool ok = s1 < 0.5 * s0 && (u1 / s1) > 3 * (u0 / s0);
    printf("rnd novelty test: seen %.4f -> %.5f, unseen %.4f -> %.4f, unseen/seen %.2f -> %.2f: %s\n",
        s0, s1, u0, u1, u0 / s0, u1 / s1, ok ? "ok" : "FAIL");
    return !ok;
}

static int rnd_stats_test() {
    const int OBS = 40, T = 16, ROWS = 24, R = 8, A = 4;
    g_obs = OBS;
    Hypers h = hyp(T, 2, 8, 8, R, 1e-3f);
    Icm* c = icm_create(&h, OBS, A, 9, R * T, ROWS, ROWS, 8);
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<double> sum(OBS, 0.0), sq(OBS, 0.0);
    double cnt = 0, worst_m = 0, worst_v = 0;
    for (int epoch = 0; epoch < 2; epoch++) {
        std::vector<float> obs((long)ROWS * T * OBS);
        for (long i = 0; i < (long)ROWS * T; i++) for (int d = 0; d < OBS; d++)
            obs[i * OBS + d] = (d % 3 == 0 ? 1000.f + 0.01f * d : d % 3 == 1 ? -3.f : 0.f) + (0.001f + 0.1f * d) * nd(rng)
                + epoch * 0.5f;
        float* d_obs = dev(obs);
        for (int r0 = 0; r0 < ROWS; r0 += R) rnd_stats_chunk(c, d_obs + (long)r0 * T * OBS, R, r0 == 0, 0);
        rnd_stats_merge(c, (long)ROWS * T, 0);
        for (long i = 0; i < (long)ROWS * T; i++) for (int d = 0; d < OBS; d++) {
            sum[d] += obs[i * OBS + d]; sq[d] += (double)obs[i * OBS + d] * obs[i * OBS + d];
        }
        cnt += (double)ROWS * T;
        cudaFree(d_obs);
    }
    std::vector<double> mean(OBS), var(OBS);
    cudaMemcpy(mean.data(), c->obs_mean, OBS * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(var.data(), c->obs_var, OBS * sizeof(double), cudaMemcpyDeviceToHost);
    for (int d = 0; d < OBS; d++) {
        double m = sum[d] / cnt, v = sq[d] / cnt - m * m;  // doubles over the same float inputs
        worst_m = fmax(worst_m, fabs(mean[d] - m) / fmax(1e-3, sqrt(fmax(v, 1e-12))));
        worst_v = fmax(worst_v, fabs(var[d] - v) / fmax(v, 1e-12));
    }
    bool ok = worst_m < 1e-3 && worst_v < 2e-2;
    printf("rnd stats test: worst mean error %.2e std, worst variance error %.2e relative: %s\n", worst_m, worst_v,
        ok ? "ok" : "FAIL");
    return !ok;
}

static int clip_test() {
    const int OBS = 16, T = 32, ROWS = 20, A = 4;
    g_obs = OBS;
    int bad = 0;
    Hypers h = hyp(T, 1, 32, 16, 8, 1e-3f);
    h.icm_gamma = 0.f;
    Icm* c = icm_create(&h, OBS, A, 5, 8 * T, ROWS, ROWS, 8);
    if (c->gamma != h.gamma) { printf("  icm_gamma 0 gave %g, not train.gamma %g\n", c->gamma, h.gamma); bad++; }
    Toy t = toy_rollout(ROWS, T, OBS, A, 9);
    RolloutBuf rb = rollout_buf(t, ROWS, T, OBS);
    float clips[] = {1e-4f, 1e6f};
    for (float clip : clips) {
        c->grad_clip = clip;
        icm_train_chunk(c, rb.observations.data, rb.actions.data, rb.terminals.data, 8, 0, 0);
        std::vector<float> g = host(c->grads, c->nparams), sc = host(c->gscale, 1);
        double q = 0;
        for (float v : g) q += (double)v * v;
        double want = sqrt(q) > clip ? clip / sqrt(q) : 1.0;
        double err = fabs(sc[0] - want) / want;
        printf("  grad clip %g: norm %.4g, scale %.6g (want %.6g)\n", clip, sqrt(q), sc[0], want);
        if (err > 1e-4) bad++;
    }
    c->grad_clip = 0.2f;
    icm_train_epoch(c, &rb, ROWS, 0, 0);
    std::vector<float> err = host(c->err_all, (long)ROWS * T);
    std::vector<float> sorted;
    for (int r = 0; r < ROWS; r++) for (int k = 0; k + 1 < T; k++) if (t.term[r * T + k + 1] == 0.f) sorted.push_back(err[r * T + k]);
    std::sort(sorted.begin(), sorted.end());
    c->reward_clip = c->scale * sorted[sorted.size() / 2];  // half the rewards capped
    icm_train_epoch(c, &rb, ROWS, 0, 0);
    err = host(c->err_all, (long)ROWS * T);
    std::vector<float> rw = host(c->rewards_int, (long)ROWS * T);
    int wrong = 0, capped = 0;
    for (int r = 0; r < ROWS; r++) for (int k = 1; k < T; k++) {
        long j = (long)r * T + k;
        float want = t.term[j] == 0.f ? fminf(c->scale * err[j - 1], c->reward_clip) : 0.f;
        if (fabsf(rw[j] - want) > 1e-6f * fmaxf(1.f, want)) wrong++;
        if (rw[j] == c->reward_clip) capped++;
    }
    printf("  reward clip %.4g: %d capped, %d wrong\n", c->reward_clip, capped, wrong);
    if (wrong || capped == 0) bad++;
    printf("clip test: %s\n", bad ? "FAIL" : "ok");
    return bad;
}

static int value_head_test() {
    const int OBS = 8, T = 8, ROWS = 10, A = 4, TRUNK = 16, NMB = 6, PAD = 1, DEST = 3;
    g_obs = OBS;
    int bad = 0;
    for (int episodic : {1, 0}) {
        Hypers h = hyp(T, 1, 8, 8, 4, 1e-3f);
        h.icm_episodic = episodic;
        Icm* c = icm_create(&h, OBS, A, 3, NMB * T, ROWS, ROWS, TRUNK);
        std::mt19937 rng(17 + episodic);
        std::normal_distribution<float> nd(0.f, 1.f);
        int n = NMB * T, real = (NMB - PAD) * T;
        std::vector<float> hh((long)n * TRUNK), rw((long)ROWS * T), term(n, 0.f), adv(n), p(TRUNK + 1);
        for (auto& v : hh) v = nd(rng);
        for (auto& v : rw) v = 0.1f * nd(rng);
        for (auto& v : adv) v = nd(rng);
        for (auto& v : p) v = 0.3f * nd(rng);
        for (int i = 0; i < n; i++) if (i % T && rng() % 5 == 0) term[i] = 1.f;
        cudaMemcpy(c->rewards_int, rw.data(), rw.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(c->vh_params, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice);
        float *d_h = dev(hh), *d_term = dev(term), *d_adv = dev(adv);
        icm_value_advantage(c, d_h, d_term, NULL, d_adv, DEST, NMB, T, PAD, 1.f, 1.f, 0);
        std::vector<float> adv_out = host(d_adv, n), g = host(c->v_g, n), vg = host(c->vh_grads, TRUNK + 1);
        // CPU reference.
        std::vector<double> v(n), a(n), ret(n), gr(n), wg(TRUNK + 1, 0.0);
        for (int i = 0; i < n; i++) {
            double s = p[TRUNK];
            for (int j = 0; j < TRUNK; j++) s += (double)hh[(long)i * TRUNK + j] * p[j];
            v[i] = s;
        }
        for (int r = 0; r < NMB; r++) {
            double lam = 0;
            long o = (long)r * T;
            a[o + T - 1] = 0; ret[o + T - 1] = v[o + T - 1];
            for (int k = T - 2; k >= 0; k--) {
                double nnt = episodic ? 1.0 - term[o + k + 1] : 1.0;
                double delta = rw[(long)(DEST + r) * T + k + 1] + h.icm_gamma * v[o + k + 1] * nnt - v[o + k];
                lam = delta + h.icm_gamma * h.gae_lambda * lam * nnt;
                a[o + k] = lam; ret[o + k] = v[o + k] + lam;
            }
        }
        double worst = 0;
        for (int i = 0; i < n; i++) {
            gr[i] = (i < real ? 1.0 / real : 0.0) * h.vf_coef * (v[i] - ret[i]);
            worst = fmax(worst, fabs(adv_out[i] - (adv[i] + a[i])));
            worst = fmax(worst, fabs(g[i] - gr[i]) * real);
            for (int j = 0; j < TRUNK; j++) wg[j] += gr[i] * hh[(long)i * TRUNK + j];
            wg[TRUNK] += gr[i];
        }
        for (int j = 0; j <= TRUNK; j++) worst = fmax(worst, fabs(vg[j] - wg[j]));
        bool ok = worst < 1e-4;
        printf("value head test (episodic %d): worst error %.2e: %s\n", episodic, worst, ok ? "ok" : "FAIL");
        bad += !ok;
    }
    return bad;
}

int main() {
    cublasCreate(&g_handle);
    icm_compute = CUBLAS_COMPUTE_32F;
    int bad = icm_gradient_test();
    bad += icm_rollout_test();
    bad += normalize_test();
    bad += rnd_gradient_test();
    bad += rnd_novelty_test();
    bad += rnd_stats_test();
    bad += clip_test();
    bad += value_head_test();
    printf(bad ? "test_icm: FAIL\n" : "test_icm: ok\n");
    return bad ? 1 : 0;
}
