// ./build.sh --test-rnd && build/test_rnd_parity
#include "../../src/pufferl.cu"

enum { ROWS = 9, TIME = 16, STATES = ROWS * TIME, WIDTH = 7371 };
static_assert(FPT_RND_INPUTS == 7371);

static void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(error));
        exit(1);
    }
}

static void same(const void* a, const void* b, size_t bytes) {
    void* x = malloc(bytes);
    void* y = malloc(bytes);
    check_cuda(cudaMemcpy(x, a, bytes, cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(y, b, bytes, cudaMemcpyDeviceToHost));
    assert(!memcmp(x, y, bytes));
    free(x);
    free(y);
}

static void compare(const char* name, const float* a, const float* b, int n,
    float atol, float rtol) {
    float* x = (float*)malloc(n * sizeof(float));
    float* y = (float*)malloc(n * sizeof(float));
    check_cuda(cudaMemcpy(x, a, n * sizeof(float), cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(y, b, n * sizeof(float), cudaMemcpyDeviceToHost));
    double diff = 0, ref = 0;
    for (int i = 0; i < n; i++) {
        double delta = x[i] - y[i];
        diff += delta * delta;
        ref += (double)y[i] * y[i];
        if (!(fabs(delta) <= atol + rtol * fabs(y[i]))) {
            fprintf(stderr, "%s[%d] %.9g vs %.9g\n", name, i, x[i], y[i]);
            abort();
        }
    }
    if (!(sqrt(diff) <= rtol * sqrt(ref) + atol)) {
        fprintf(stderr, "%s L2 error %g reference %g\n", name, sqrt(diff), sqrt(ref));
        abort();
    }
    free(x);
    free(y);
}

static int step_of(int* ptr) {
    int value;
    check_cuda(cudaMemcpy(&value, ptr, sizeof(value), cudaMemcpyDeviceToHost));
    return value;
}

static void sampling() {
    RndMt mt = {};
    mt.state[0] = 7919;
    for (unsigned i = 1; i < 624; i++) {
        unsigned x = mt.state[i - 1];
        mt.state[i] = 1812433253u * (x ^ (x >> 30)) + i;
    }
    float w[4096];
    rnd_init(&mt, w, 4096, 1, 1.f);
    unsigned long long hash = 1469598103934665603ull;
    for (int i = 0; i < 4096; i++) {
        unsigned bits;
        memcpy(&bits, w + i, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ull;
    }
    // Golden from the original MT19937 uniform float distribution on [-1, 1).
    assert(hash == 18307989323453228897ull);
    puts("PASS MT19937 seed 7919");
    int expected[] = {4058, 4133, 4189, 4045};
    for (int epoch = 0; epoch < 4; epoch++) {
        int total = 0, largest = 0;
        for (int j = 0; j < 128; j++) {
            int count = 0;
            for (int i = 0; i < 4096; i++) {
                count += rnd_kept(1.f / 128, epoch * 128 + j, j * 4096 + i);
            }
            total += count;
            largest = max(largest, count);
        }
        assert(total == expected[epoch] && largest > 32);
    }
    puts("PASS four full rollout keep schedules");
}

__global__ void fixture(precision_t* obs, precision_t* terminals, int n, int epoch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int b = i + epoch * 7;
    precision_t* o = obs + i * FPT_OBS;
    for (int j = 0; j < 64; j++) {
        o[j] = from_float(((b * (j + 1) + j) % 31 - 15) / 32.f);
    }
    o[0] = from_float(2.f);
    o[1] = from_float(i == 0 ? 1.f : 0.f);
    for (int j = 0; j < 221; j++) {
        o[64 + j] = from_float((float)((b * 3 + j) % 204 - 2));
    }
    for (int j = 0; j < 49; j++) {
        precision_t* e = o + 285 + j * 24;
        e[0] = from_float((float)((b + j) % 74));
        for (int f = 1; f < 24; f++) {
            e[f] = from_float(((b + f * j) % 17 - 8) / 16.f);
        }
    }
    terminals[i] = from_float((float)(i % 19 == 5));
}

// Original dense semantic expansion, separate whitening and fixed-order statistics.
__global__ void dense_raw(const precision_t* obs, float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * WIDTH) {
        return;
    }
    const precision_t* o = obs + (i / WIDTH) * FPT_OBS;
    int d = i % WIDTH;
    if (d < 64) {
        x[i] = to_float(o[d]);
    } else if (d < 2716) {
        int cell = (d - 64) / 12;
        x[i] = fpt_terrain_feature((int)to_float(o[64 + cell]), (d - 64) % 12,
            cell, to_float(o[FPT_P_GRID_DX]), to_float(o[FPT_P_ANCHOR_Y]),
            to_float(o[FPT_P_SCROLL_FRACTION]));
    } else {
        const precision_t* e = o + 285 + (d - 2716) / 95 * 24;
        int type = (int)to_float(e[0]), f = (d - 2716) % 95;
        x[i] = type <= 0 || type >= 72 ? 0.f
            : f < 23 ? to_float(e[1 + f]) : (float)(f - 23 == type);
    }
}

__global__ void dense_stats(const float* x, double* mean, double* var,
    float* wm, float* inv, int chunk, int epoch) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= WIDTH) {
        return;
    }
    float shift = epoch ? (float)mean[d] : x[d];
    double sum = 0, sq = 0;
    for (int base = 0; base < STATES; base += chunk) {
        int n = min(chunk, STATES - base);
        double cs = 0, cq = 0;
        for (int y = 0; y < 16; y++) {
            float s = 0, q = 0;
            for (int i = n * y / 16; i < n * (y + 1) / 16; i++) {
                float v = x[(base + i) * WIDTH + d] - shift;
                s += v;
                q += v * v;
            }
            cs += s;
            cq += q;
        }
        sum += cs;
        sq += cq;
    }
    // Match the fused variance subtraction in rnd_obs_merge on Pascal.
    double n = STATES, m = sum / n, vb = fmax(fma(-m, m, sq / n), 0.0);
    double c = epoch * n, tot = c + n, delta = shift + m - mean[d];
    mean[d] += delta * n / tot;
    var[d] = (var[d] * c + vb * n + delta * delta * c * n / tot) / tot;
    wm[d] = mean[d];
    inv[d] = 1.0 / sqrt(fmax(var[d], 1e-8));
}

__global__ void dense_whiten(float* x, float* mean, float* inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < STATES * WIDTH) {
        int d = i % WIDTH;
        x[i] = fminf(fmaxf((x[i] - mean[d]) * inv[d], -5.f), 5.f);
    }
}

__global__ void dense_grad(float* dy, float* p, float* t, int base,
    int n, int F, float keep, int* step) {
    __shared__ int mask[64];
    int i = threadIdx.x;
    unsigned x = (unsigned)*step * 0x9E3779B1u ^ (base + i + 0x7F4A7C15u);
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    mask[i] = i < n && (x >> 8) / 16777216.f < keep;
    __syncthreads();
    int count = 0;
    for (int j = 0; j < n; j++) {
        count += mask[j];
    }
    for (int j = i * F; j < (i + 1) * F && i < n; j++) {
        dy[j] = mask[i] / fmaxf(count, 1.f) * 2.f / F * (p[j] - t[j]);
    }
}

__global__ void increment(int* step) {
    (*step)++;
}

__global__ void dense_norm(const float* ret_all, long n, double* norm) {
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
        double m = sh[0] / n, vb = fmax(sh[RND_RED] / n - m * m, 0.0),
            c = norm[0], tot = c + n, delta = m - norm[1];
        norm[1] += delta * n / tot;
        norm[2] = (norm[2] * c + vb * n + delta * delta * c * n / tot) / tot;
        norm[0] = tot;
    }
}

__global__ void dense_adam(float* p, const float* g, float* m, float* v, long n,
    float lr, const int* step,
    const float* gscale) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float t = (float)*step, gi = gscale ? g[i] * *gscale : g[i];
    float mi = m[i] = b1 * m[i] + (1.f - b1) * gi;
    float vi = v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
    p[i] -= lr * (mi / (1.f - powf(b1, t))) / (sqrtf(vi / (1.f - powf(b2, t))) + eps);
}

static void dense_forward(Rnd* c, int n, cudaStream_t s) {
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

static void dense_backward(Rnd* c, int n, int base, cudaStream_t s) {
    int D = c->D, H = c->H, F = c->F;
    float* P = c->params;
    float* G = c->grads;
    dense_grad<<<1, 64, 0, s>>>(c->dPout, c->Pout, c->Tout, base,
        n, F, c->keep, c->step);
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
    const float* gscale = NULL;
    if (c->grad_clip > 0) {
        rnd_gnorm_partial<<<RND_GBLOCKS, RND_RED, 0, s>>>(c->grads, c->nparams, c->gpart);
        rnd_gnorm_scale<<<1, RND_RED, 0, s>>>(c->gpart, c->grad_clip, c->gscale, c->log_acc);
        gscale = c->gscale;
    }
    increment<<<1, 1, 0, s>>>(c->step);
    dense_adam<<<rnd_grid(c->nparams), BLOCK_SIZE, 0, s>>>(
        c->params, c->grads, c->adam_m, c->adam_v,
        c->nparams, c->lr, c->step, gscale);
}

static void dense_epoch(Rnd* c, RolloutBuf* r, float* raw, int epoch) {
    int size = c->R * TIME;
    dense_raw<<<rnd_grid(STATES * WIDTH), 256>>>(r->observations.data, raw, STATES);
    dense_stats<<<rnd_grid(WIDTH), 256>>>(raw, c->obs_mean, c->obs_var,
        c->wmean, c->winv, size, epoch);
    dense_whiten<<<rnd_grid(STATES * WIDTH), 256>>>(raw, c->wmean, c->winv);
    for (int base = 0; base < STATES; base += size) {
        int n = min(size, STATES - base);
        c->X = raw + base * WIDTH;
        dense_forward(c, n, 0);
        rnd_state_err<<<rnd_grid(n * 32), 256>>>(c->Pout, c->Tout, c->err, n, c->F);
        rnd_credit<<<1, 256>>>(r->terminals.data + base, c->err,
            c->err_all, c->valid_all, c->state_err_all, base, n, TIME);
    }
    rnd_filter<<<1, 256>>>(c->err_all, c->filt, c->ret_all, ROWS, TIME, c->gamma);
    dense_norm<<<1, RND_RED>>>(c->ret_all, STATES, c->norm);
    rnd_reward<<<1, 256>>>(c->rewards_int, c->err_all, c->valid_all,
        c->norm, STATES, c->scale, 1, c->reward_clip);
    for (int base = 0; base < STATES; base += size) {
        int n = min(size, STATES - base);
        c->X = raw + base * WIDTH;
        dense_forward(c, n, 0);
        dense_backward(c, n, base, 0);
    }
}

static void dense_test(Hypers* h, RolloutBuf* r, int tf32) {
    rnd_compute = tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    Rnd* a = rnd_create(h, FPT_OBS, 7919, STATES, ROWS, 256, NULL, 0);
    Rnd* b = rnd_create(h, FPT_OBS, 7919, STATES, ROWS, 256, NULL, 0);
    float* raw = rnd_alloc(STATES * WIDTH);
    float* gathered = rnd_alloc(STATES * WIDTH);
    float keeps[] = {.75f, 1e-10f, .125f, .5f, 1.f};
    for (int epoch = 0; epoch < 5; epoch++) {
        a->keep = b->keep = keeps[epoch];
        fixture<<<1, 256>>>(r->observations.data, r->terminals.data, STATES, epoch);
        rnd_train_epoch(a, r, ROWS, 0);
        dense_epoch(b, r, raw, epoch);
        check_cuda(cudaDeviceSynchronize());
        assert(step_of(a->step) == 3 * (epoch + 1));
        assert(step_of(a->step) == step_of(b->step));
        int used = 0;
        for (int j = 0; j < 3; j++) {
            assert(a->chunk[j].offset == used);
            for (int i = 64 * j; i < min(64 * (j + 1), (int)STATES); i++) {
                if (rnd_kept(a->keep, 3 * epoch + j, i)) {
                    assert(a->host_indices[used++] == i);
                }
            }
            assert(a->chunk[j].count == used - a->chunk[j].offset);
        }
        assert(epoch != 0 || a->chunk[0].count > 32);
        assert(epoch != 1 || used == 0);
        same(a->obs_mean, b->obs_mean, WIDTH * sizeof(double));
        same(a->obs_var, b->obs_var, WIDTH * sizeof(double));
        same(a->wmean, b->wmean, WIDTH * sizeof(float));
        same(a->winv, b->winv, WIDTH * sizeof(float));
        custom_rnd_features(gathered, r->observations.data, STATES,
            NULL, a->wmean, a->winv, 0);
        same(gathered, raw, STATES * WIDTH * sizeof(float));
        if (used) {
            custom_rnd_features(gathered, r->observations.data, used,
                a->indices, a->wmean, a->winv, 0);
            for (int i = 0; i < used; i++) {
                same(gathered + i * WIDTH, raw + a->host_indices[i] * WIDTH,
                    WIDTH * sizeof(float));
            }
        }
        int n = a->nparams;
        float tol = tf32 ? .004f : .00003f;
        compare("predictor", a->params, b->params, n, tf32 ? .00025f : .00001f,
            tf32 ? .001f : .00003f);
        compare("gradient", a->grads, b->grads, n, tf32 ? .0008f : .000005f, tol);
        compare("moment", a->adam_m, b->adam_m, n, tf32 ? .00002f : 1e-7f, tol);
        compare("scores", a->state_err_all, b->state_err_all, STATES, tol, tol);
        compare("filter", a->ret_all, b->ret_all, STATES, tol, tol);
        precision_t x[STATES], y[STATES];
        check_cuda(cudaMemcpy(x, a->rewards_int, sizeof(x), cudaMemcpyDeviceToHost));
        check_cuda(cudaMemcpy(y, b->rewards_int, sizeof(y), cudaMemcpyDeviceToHost));
        for (int i = 0; i < STATES; i++) {
            float v = to_float(y[i]);
            assert(fabsf(to_float(x[i]) - v) <= .009f * v + 1e-6f);
            if (i % TIME == 0 || i % 19 == 5) {
                assert(to_float(x[i]) == 0.f);
            }
        }
        printf("PASS dense %s epoch %d kept %d\n", tf32 ? "TF32" : "FP32", epoch, used);
    }
}

__global__ void vh_fixture(precision_t* h, float* g, int n, int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * H) {
        h[i] = from_float(((i * 7) % 47 - 23) / 32.f);
    }
    if (i < n) {
        g[i] = sinf(i * .01f) / n;
    }
}

__global__ void serial_vh(precision_t* h, float* g, float* grad, int n, int H) {
    int j = threadIdx.x;
    float sum = 0;
    for (int i = 0; i < n; i++) {
        sum += g[i] * to_float(h[i * H + j]);
    }
    grad[j] = sum;
}

static void vh_test() {
    int n = 8192, H = 256;
    precision_t* h = (precision_t*)rnd_alloc_bytes(n * H * sizeof(precision_t));
    float* g = rnd_alloc(n);
    float* partial = rnd_alloc(H * RND_VH_SLICES);
    float* serial = rnd_alloc(H);
    float* result = rnd_alloc(H);
    vh_fixture<<<rnd_grid(n * H), 256>>>(h, g, n, H);
    serial_vh<<<1, H>>>(h, g, serial, n, H);
    rnd_vh_partial<<<dim3(4, RND_VH_SLICES), 64>>>(g, h, partial, n, H);
    rnd_vh_wgrad<<<1, H>>>(partial, result, H);
    compare("value head", result, serial, H, 1e-7f, 1e-4f);
    puts("PASS 8192-row intrinsic value gradient");
}

__global__ void sum_pair(double* x, const double* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += y[i];
    }
}

__global__ void avg_pair(float* x, const float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = .5f * (x[i] + y[i]);
    }
}

static void ranks_test(Hypers* h, RolloutBuf* r) {
    rnd_compute = CUBLAS_COMPUTE_32F;
    Rnd* ranks[3];
    precision_t* obs = r->observations.data;
    fixture<<<1, 256>>>(obs, r->terminals.data, STATES, 0);
    precision_t ten = from_float(10.f);
    for (int i = 2; i < 4; i++) {
        check_cuda(cudaMemcpy(obs + i * FPT_OBS, &ten, sizeof(ten), cudaMemcpyHostToDevice));
    }
    float returns[] = {1, 3, 7, 9};
    int D = WIDTH;
    for (int i = 0; i < 3; i++) {
        Rnd* c = rnd_create(h, FPT_OBS, 42, STATES, ROWS, 256, NULL, 0);
        ranks[i] = c;
        int base = i == 1 ? 2 : 0, n = i == 2 ? 4 : 2;
        // Each rank receives the same first vector from rank zero.
        rnd_set_shift<<<rnd_grid(D), 256>>>(c->shift, obs, NULL, D);
        rnd_obs_partial<<<dim3(rnd_grid(D), RND_SLICES), 256>>>(
            obs + base * FPT_OBS, c->shift, c->part_s, c->part_q, n, D);
        rnd_obs_reduce<<<rnd_grid(D), 256>>>(c->part_s, c->part_q,
            c->obs_sum, c->obs_sq, D, n);
        check_cuda(cudaMemcpy(c->ret_all, returns + base, n * sizeof(float),
            cudaMemcpyHostToDevice));
        rnd_norm_local<<<1, RND_RED>>>(c->ret_all, n, c->batch);
    }
    Rnd* a = ranks[0];
    Rnd* b = ranks[1];
    Rnd* ref = ranks[2];
    sum_pair<<<rnd_grid(2 * D + 1), 256>>>(a->obs_sum, b->obs_sum, 2 * D + 1);
    sum_pair<<<1, 3>>>(a->batch, b->batch, 3);
    for (int i = 0; i < 3; i += 2) {
        Rnd* c = ranks[i];
        rnd_obs_merge<<<rnd_grid(D), 256>>>(c->obs_mean, c->obs_var, c->obs_count,
            c->obs_sum, c->obs_sq, c->shift, c->wmean, c->winv, D);
        rnd_count_add<<<1, 1>>>(c->obs_count, c->obs_sq + D);
        rnd_norm_merge<<<1, 1>>>(c->batch, c->norm);
    }
    same(a->obs_mean, ref->obs_mean, D * sizeof(double));
    same(a->obs_var, ref->obs_var, D * sizeof(double));
    same(a->norm, ref->norm, 3 * sizeof(double));
    double mean, var, norm[3];
    check_cuda(cudaMemcpy(&mean, a->obs_mean, sizeof(mean), cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(&var, a->obs_var, sizeof(var), cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(norm, a->norm, sizeof(norm), cudaMemcpyDeviceToHost));
    assert(mean == 6 && var == 16);
    assert(norm[0] == 4 && norm[1] == 5 && norm[2] == 10);
    check_cuda(cudaMemcpy(b->wmean, a->wmean, D * sizeof(float), cudaMemcpyDeviceToDevice));
    check_cuda(cudaMemcpy(b->winv, a->winv, D * sizeof(float), cudaMemcpyDeviceToDevice));
    rnd_train_chunk(a, obs, NULL, 2, 0);
    rnd_train_chunk(b, obs + 2 * FPT_OBS, NULL, 2, 0);
    rnd_train_chunk(ref, obs, NULL, 4, 0);
    int n = a->nparams;
    avg_pair<<<rnd_grid(n), 256>>>(a->grads, b->grads, n);
    compare("two rank gradient", a->grads, ref->grads, n, 1e-6f, 1e-5f);

    int H = a->trunk;
    precision_t* hidden = (precision_t*)rnd_alloc_bytes(2 * TIME * H * sizeof(precision_t));
    vh_fixture<<<rnd_grid(2 * TIME * H), 256>>>(hidden, a->v_g, 2 * TIME, H);
    for (int i = 0; i < 3; i++) {
        Rnd* c = ranks[i];
        int base = i == 1 ? TIME : 0;
        int rows = i == 2 ? 2 : 1;
        check_cuda(cudaMemcpy(c->rewards_int, obs + base, rows * TIME * sizeof(precision_t),
            cudaMemcpyDeviceToDevice));
        rnd_value_advantage(c, hidden + base * H, r->terminals.data + base,
            NULL, c->v_adv, 0, rows, TIME, 1.f, 1.f, 0);
    }
    avg_pair<<<2, 256>>>(a->vh_grads, b->vh_grads, H + 1);
    compare("two rank head", a->vh_grads, ref->vh_grads, H + 1, 1e-6f, 1e-5f);
    puts("PASS simulated ranks, shared shift, return merge and both gradient averages");
    rnd_compute = CUBLAS_COMPUTE_32F_FAST_TF32;
}

// Drive the real trainer on two alternating slots with identical synthetic rollouts.
// Keep copies of the eager state at every epoch, including both graph warmups.
static void graph_test(const char* encoder) {
    enum { EPOCHS = 6, B = 16, T = 16 };
    float* weights[EPOCHS];
    float* heads[EPOCHS];
    float* filters[EPOCHS];
    float* policies[EPOCHS];
    for (int mode = -1; mode <= 1; mode++) {
        Ini ini = {};
        puf_ini_load_env(&ini, PUFFER_ENV_NAME, 0, NULL);
        puf_ini_put(&ini, "base.cudagraphs", mode < 0 ? "-1" : mode ? "1" : "0");
        puf_ini_put(&ini, "base.async", "1");
        puf_ini_put(&ini, "base.reset_every_horizon", "0");
        puf_ini_put(&ini, "vec.total_agents", "16");
        puf_ini_put(&ini, "vec.num_buffers", "1");
        puf_ini_put(&ini, "vec.num_threads", "1");
        puf_ini_put(&ini, "policy.mario_encoder", encoder);
        puf_ini_put(&ini, "policy.hidden_size", "64");
        puf_ini_put(&ini, "train.shuffle_agents", "1");
        puf_ini_put(&ini, "train.horizon", "16");
        puf_ini_put(&ini, "train.minibatch_size", "128");
        puf_ini_put(&ini, "train.replay_ratio", "1");
        puf_ini_put(&ini, "train.rnd", "1");
        puf_ini_put(&ini, "train.rnd_rows", "4");
        puf_ini_put(&ini, "train.rnd_hidden", "32");
        puf_ini_put(&ini, "train.rnd_features", "32");
        puf_ini_put(&ini, "train.rnd_keep", "0.125");
        // Use the evaluation environment setup to omit the practice archive.
        PUF_CONFIGURE(&ini, "eval");
        TrainContext ctx = {.world_size = 1, .artifact_owner = 1};
        PuffeRL* p = create_pufferl(&ini, &ctx);
        Rnd* c = p->rnd;
        assert(p->hypers.cudagraphs == (mode >= 0));
        float history[B] = {};
        for (int e = 0; e < EPOCHS; e++) {
            int slot = e % 2;
            p->async_ready_slot = slot;
            RolloutBuf src = rollout_time_view(&p->rollouts, slot * T, T);
            cudaStream_t s = p->train_stream;
            fixture<<<1, B * T, 0, s>>>(src.observations.data, src.terminals.data, B * T, e);
            cudaMemsetAsync(src.actions.data, 0, numel(src.actions.shape) * sizeof(float), s);
            cudaMemsetAsync(src.values.data, 0, B * T * sizeof(precision_t), s);
            cudaMemsetAsync(src.logprobs.data, 0, B * T * sizeof(precision_t), s);
            cudaMemsetAsync(src.rewards.data, 0, B * T * sizeof(precision_t), s);
            Prec carry = init_slot(src.initial_states, slot);
            std::vector<precision_t> before(numel(carry.shape)), after(before.size());
            for (int i = 0; i < before.size(); i++)
                before[i] = from_float(((i / 64 + e) % 32) / 32.f);
            check_cuda(cudaMemcpyAsync(carry.data, before.data(), before.size() * sizeof(precision_t),
                cudaMemcpyHostToDevice, s));
            train_impl(p, &src);
            check_cuda(cudaMemcpy(after.data(), p->train_state.data, after.size() * sizeof(precision_t),
                cudaMemcpyDeviceToHost));
            for (int i = 0; i < after.size(); ++i) {
                int row = i / 64 % B;
                assert(to_float(after[i]) == to_float(before[i + (p->h_perm[row] - row) * 64]));
            }
            check_cuda(cudaGetLastError());
            assert((p->train_cudagraph[slot] != NULL) == (mode >= 0));
            assert(step_of(c->step) == (e + 1) * 4);
            assert(step_of(c->vh_step) == (e + 1) * 2);
            float errors[B * T], filt[B];
            check_cuda(cudaMemcpy(errors, c->err_all, sizeof(errors), cudaMemcpyDeviceToHost));
            check_cuda(cudaMemcpy(filt, c->filt, sizeof(filt), cudaMemcpyDeviceToHost));
            for (int i = 0; i < B; i++) {
                int agent = p->h_perm[i];
                for (int t = 0; t < T; t++) {
                    history[agent] = fmaf(history[agent], c->gamma, errors[i * T + t]);
                }
                assert(filt[agent] == history[agent] && filt[agent] > 0);
            }
            Float policy = p->policies[0].master_weights;
            long n = numel(policy.shape);
            if (mode < 0) {
                policies[e] = rnd_alloc(n);
                check_cuda(cudaMemcpy(policies[e], policy.data, n * sizeof(float), cudaMemcpyDeviceToDevice));
                weights[e] = rnd_alloc(c->nparams);
                heads[e] = rnd_alloc(c->trunk + 1);
                filters[e] = rnd_alloc(B);
                check_cuda(cudaMemcpy(weights[e], c->params, c->nparams * sizeof(float),
                    cudaMemcpyDeviceToDevice));
                check_cuda(cudaMemcpy(heads[e], c->vh_params, (c->trunk + 1) * sizeof(float),
                    cudaMemcpyDeviceToDevice));
                check_cuda(cudaMemcpy(filters[e], c->filt, B * sizeof(float),
                    cudaMemcpyDeviceToDevice));
            } else {
                same(c->params, weights[e], c->nparams * sizeof(float));
                same(c->filt, filters[e], B * sizeof(float));
                same(c->vh_params, heads[e], (c->trunk + 1) * sizeof(float));
                same(policy.data, policies[e], n * sizeof(float));
            }
        }
        close_pufferl(p);
        puf_ini_free(&ini);
        printf("PASS %s train_impl cudagraphs=%d both slots and counters\n", encoder, mode);
    }
}

int main() {
    setbuf(stdout, NULL);
    sampling();
    int devices = 0;
    cudaError_t status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess || devices == 0) {
        fprintf(stderr, "SKIP GPU tests: %s (%d devices)\n",
            cudaGetErrorString(status), devices);
        return 77;
    }
    cublas_init_handle();
    Hypers h = {};
    h.world_size = 1;
    h.rnd = h.rnd_normalize = 1;
    h.rnd_scale = .25f;
    h.rnd_lr = .0001f;
    h.rnd_grad_clip = .2f;
    h.rnd_reward_clip = 1.f;
    h.rnd_keep = .125f;
    h.rnd_hidden = h.rnd_features = 32;
    h.horizon = TIME;
    h.rnd_rows = 4;
    h.rnd_gamma = .99f;
    h.gae_lambda = .95f;
    h.vf_coef = .5f;
    RolloutBuf r = {};
    r.observations.shape[0] = ROWS;
    r.observations.shape[1] = TIME;
    r.observations.shape[2] = FPT_OBS;
    r.observations.data = (precision_t*)rnd_alloc_bytes(STATES * FPT_OBS * sizeof(precision_t));
    r.terminals.data = (precision_t*)rnd_alloc_bytes(STATES * sizeof(precision_t));
    dense_test(&h, &r, 0);
    dense_test(&h, &r, 1);
    vh_test();
    ranks_test(&h, &r);
    graph_test("spatial_mlp");
    graph_test("spatial_mixer");
    check_cuda(cudaDeviceSynchronize());
    puts("PASS RND parity");
    return 0;
}
