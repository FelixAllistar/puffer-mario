// One residual block on the channels-last Mario terrain grid.
namespace mario_mixer {
constexpr int MIX_H = FPT_GRID_H, MIX_W = FPT_GRID_W, MIX_C = 8;
constexpr int tiles = MIX_H * MIX_W, grid = tiles * MIX_C;
constexpr int vocab = 258; // two unknown states followed by the 256 tile IDs
constexpr int width = grid + FPT_PLAYER_FEATURES + 4 + FPT_S_K * FPT_S_FIELDS;
constexpr int words = (tiles + 31) / 32;
static_assert(width % 8 == 0);

__device__ int tile_id(const precision_t* input, int tile) {
    return 2 + (int)to_float(input[FPT_TERRAIN_OFFSET + tile]);
}

// Preserve player coordinates and the spatial MLP's nearest-entity features.
// One thread ranks each entity, breaking distance ties in observation order.
__device__ void side_features(precision_t* dst, const precision_t* input) {
    __shared__ float dist[FPT_ENTITY_COUNT];
    __shared__ int slots[FPT_S_K];
    int t = threadIdx.x;
    if (t < FPT_PLAYER_FEATURES) dst[t] = input[t];
    if (t < 4) {
        float p = t < 2 ? .5f - 16 * to_float(input[FPT_P_GRID_DX])
                        : 16 * to_float(input[FPT_P_ANCHOR_Y]);
        float f = p - floorf(p);
        dst[FPT_PLAYER_FEATURES + t] = from_float(t & 1 ? 1 - f : f);
    }
    if (t < FPT_S_K) slots[t] = -1;
    if (t < FPT_ENTITY_COUNT) {
        auto* e = input + FPT_ENTITY_OFFSET + t * FPT_ENTITY_FEATURES;
        float type = to_float(e[0]), dx = to_float(e[1]), dy = to_float(e[2]);
        dist[t] = type > 0 && type < FPT_ENTITY_TYPES && to_float(e[FPT_E_ACTIVE]) != 0
            ? dx * dx + dy * dy : INFINITY;
    }
    __syncthreads();
    if (t < FPT_ENTITY_COUNT && dist[t] < INFINITY) {
        int rank = 0;
        for (int j = 0; j < FPT_ENTITY_COUNT; ++j)
            rank += dist[j] < dist[t] || (dist[j] == dist[t] && j < t);
        if (rank < FPT_S_K) slots[rank] = t;
    }
    __syncthreads();
    if (t < FPT_S_K * FPT_S_FIELDS) {
        int k = slots[t / FPT_S_FIELDS], j = t % FPT_S_FIELDS;
        float v = 0;
        if (k >= 0) {
            auto* e = input + FPT_ENTITY_OFFSET + k * FPT_ENTITY_FEATURES;
            v = j < 12 ? to_float(e[fpt_entity_field(j)]) : j - 12 == fpt_entity_class((int)to_float(e[0]));
        }
        dst[FPT_PLAYER_FEATURES + 4 + t] = from_float(v);
    }
}

// Spatial matrices are [output position, input position, channel] for
// contiguous warp reads. These offsets also define the partial gradient layout.
constexpr int row = vocab * MIX_C;
constexpr int br = row + MIX_W * MIX_W * MIX_C;
constexpr int col = br + MIX_W * MIX_C;
constexpr int bc = col + MIX_H * MIX_H * MIX_C;
constexpr int channel = bc + MIX_H * MIX_C;
constexpr int bias = channel + MIX_C * MIX_C;
constexpr int count = bias + MIX_C;
static_assert(MIX_C % 8 == 0, "Keep each registered tensor 16-byte aligned");

struct Weights {
    Prec embed, wr, br, wc, bc, wch, bch, proj;
};

struct Buffers {
    Prec features, out, obs, upstream;
    Float partial;
    Weights grad;
};

static void* create_weights(void* self) {
    auto* w = (Weights*)calloc(1, sizeof(Weights));
    w->embed = {.shape = {vocab, MIX_C}};
    w->wr = {.shape = {MIX_W, MIX_W * MIX_C}};
    w->br = {.shape = {MIX_W * MIX_C}};
    w->wc = {.shape = {MIX_H, MIX_H * MIX_C}};
    w->bc = {.shape = {MIX_H * MIX_C}};
    w->wch = {.shape = {MIX_C, MIX_C}};
    w->bch = {.shape = {MIX_C}};
    w->proj = {.shape = {((Encoder*)self)->out_dim, width}};
    return w;
}

static void register_weights(void* ptr, Allocator* alloc) {
    auto& w = *(Weights*)ptr;
    for (Prec* t : {&w.embed, &w.wr, &w.br, &w.wc, &w.bc, &w.wch, &w.bch, &w.proj})
        alloc_register(alloc, t);
}

static void init(void* ptr, ulong* seed, cudaStream_t stream) {
    auto& w = *(Weights*)ptr;
    puf_normal_init(&w.embed, 1.f, (*seed)++, stream);
    // Each spatial output has only W or H inputs despite the packed layout.
    for (Prec* t : {&w.wr, &w.wc})
        puf_kaiming_init(t, sqrtf(6.f * MIX_C), (*seed)++, stream);
    puf_kaiming_init(&w.wch, sqrtf(1.5f), (*seed)++, stream);
    puf_kaiming_init(&w.proj, sqrtf(2.f), (*seed)++, stream);
    for (Prec* t : {&w.br, &w.bc, &w.bch})
        cudaMemsetAsync(t->data, 0, numel(t->shape) * sizeof(precision_t), stream);
}

static void rollout(void* ptr, void* acts, Allocator* alloc, int batch) {
    auto& a = *(Buffers*)acts;
    a.features = {.shape = {batch, width}};
    a.out = {.shape = {batch, ((Weights*)ptr)->proj.shape[0]}};
    alloc_register(alloc, &a.features);
    alloc_register(alloc, &a.out);
}

static void train(void* ptr, void* acts, Allocator* alloc, Allocator* grads, int batch) {
    rollout(ptr, acts, alloc, batch);
    auto& a = *(Buffers*)acts;
    a.obs = {.shape = {batch, FPT_OBS}};
    a.upstream = {.shape = {batch, width}};
    a.partial = {.shape = {min(batch, 1024), count}};
    alloc_register(alloc, &a.obs);
    alloc_register(alloc, &a.upstream);
    alloc_register(alloc, &a.partial);
    a.grad = *(Weights*)ptr;
    register_weights(&a.grad, grads);
}

template<int N, int stride, bool transpose = false>
__device__ void spatial(float* dst, const float* src, const precision_t* w,
        const precision_t* b, const float* activation = nullptr) {
    for (int i = threadIdx.x; i < grid; i += blockDim.x) {
        int c = i % MIX_C, pos = i / stride % N;
        float sum = transpose ? 0.f : to_float(b[pos * MIX_C + c]);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            int k = transpose ? j * N + pos : pos * N + j;
            sum += src[i + (j - pos) * stride] * to_float(w[k * MIX_C + c]);
        }
        dst[i] = transpose ? (!activation || activation[i] > 0.f ? sum : 0.f) : fmaxf(sum, 0.f);
    }
    __syncthreads();
}

template<int N, int stride, int repeats, int step>
__device__ void spatial_grad(float* partial, const float* src, const float* dy) {
    // One owner per weight or bias, summed over the orthogonal axis.
    for (int i = threadIdx.x; i < (N + 1) * N * MIX_C; i += blockDim.x) {
        bool is_bias = i >= N * N * MIX_C;
        int out = is_bias ? i / MIX_C % N : i / MIX_C / N;
        int in = i / MIX_C % N, c = i % MIX_C;
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < repeats; ++j) {
            int base = j * step + c;
            sum += dy[base + out * stride] * (is_bias ? 1.f : src[base + in * stride]);
        }
        partial[i] += sum;
    }
}

template<bool backward>
__global__ void mix(Weights w, const precision_t* obs, precision_t* features,
        float* partials, int batch) {
    __shared__ float x[grid], r[grid], z[grid];
    __shared__ float dy[backward ? grid : 1], dz[backward ? grid : 1];
    __shared__ unsigned hits[backward ? vocab * words : 1];
    int t = threadIdx.x;
    if constexpr (backward) {
        partials += blockIdx.x * count;
        for (int i = t; i < count; i += blockDim.x) partials[i] = 0.f;
    }
    for (int n = blockIdx.x; n < batch; n += gridDim.x) {
        auto* input = obs + (long)n * FPT_OBS;
        auto* f = features + (long)n * width;
        // Recompute the two ReLU stages in backward instead of saving grids.
        for (int i = t; i < grid; i += blockDim.x) {
            int id = tile_id(input, i / MIX_C);
            x[i] = to_float(w.embed.data[id * MIX_C + i % MIX_C]);
            if constexpr (backward) dy[i] = to_float(f[i]);
        }
        __syncthreads();
        spatial<MIX_W, MIX_C>(r, x, w.wr.data, w.br.data);
        spatial<MIX_H, MIX_W * MIX_C>(z, r, w.wc.data, w.bc.data);
        if constexpr (!backward) {
            for (int i = t; i < grid; i += blockDim.x) {
                int c = i % MIX_C;
                float sum = to_float(w.bch.data[c]);
                #pragma unroll
                for (int j = 0; j < MIX_C; ++j)
                    sum += z[i - c + j] * to_float(w.wch.data[c * MIX_C + j]);
                f[i] = from_float(x[i] + sum);
            }
            side_features(f + grid, input);
        } else {
            for (int i = t; i < grid; i += blockDim.x) {
                int c = i % MIX_C;
                float sum = 0.f;
                #pragma unroll
                for (int j = 0; j < MIX_C; ++j)
                    sum += dy[i - c + j] * to_float(w.wch.data[j * MIX_C + c]);
                dz[i] = z[i] > 0.f ? sum : 0.f;
            }
            for (int i = t; i < MIX_C * (MIX_C + 1); i += blockDim.x) {
                bool is_bias = i >= MIX_C * MIX_C;
                int out = is_bias ? i % MIX_C : i / MIX_C;
                float sum = 0.f;
                #pragma unroll 4
                for (int j = 0; j < grid; j += MIX_C)
                    sum += dy[j + out] * (is_bias ? 1.f : z[j + i % MIX_C]);
                partials[channel + i] += sum;
            }
            __syncthreads();
            spatial_grad<MIX_H, MIX_W * MIX_C, MIX_W, MIX_C>(partials + col, r, dz);
            // Reuse z for dRow and r for dX once their last readers finish.
            spatial<MIX_H, MIX_W * MIX_C, true>(z, dz, w.wc.data, nullptr, r);
            spatial_grad<MIX_W, MIX_C, MIX_H, MIX_W * MIX_C>(partials + row, x, z);
            // The embedding input is linear, so dX has no ReLU mask.
            spatial<MIX_W, MIX_C, true>(r, z, w.wr.data, nullptr);

            // Invert the tile IDs with one shared bit per occurrence. The
            // embedding sums then run in tile order without floating atomics.
            for (int i = t; i < vocab * words; i += blockDim.x) hits[i] = 0;
            __syncthreads();
            for (int tile = t; tile < tiles; tile += blockDim.x) {
                int id = tile_id(input, tile);
                atomicOr(hits + id * words + tile / 32, 1u << (tile % 32));
            }
            __syncthreads();
            for (int i = t; i < row; i += blockDim.x) {
                float sum = 0.f;
                for (int j = 0; j < words; ++j) {
                    unsigned mask = hits[i / MIX_C * words + j];
                    while (mask) {
                        int k = (32 * j + __ffs(mask) - 1) * MIX_C + i % MIX_C;
                        sum += dy[k] + r[k];
                        mask &= mask - 1;
                    }
                }
                partials[i] += sum;
            }
            __syncthreads();
        }
    }
}

// Register order is identical to the contiguous, aligned partial layout.
__global__ void reduce(precision_t* grad, const float* partial, int blocks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float sum = 0.f;
    for (int j = 0; j < blocks; ++j) sum += partial[j * count + i];
    grad[i] = from_float(sum);
}

static Prec forward(void* ptr, void* acts, Prec input, cudaStream_t stream) {
    auto& w = *(Weights*)ptr;
    auto& a = *(Buffers*)acts;
    int batch = input.shape[0];
    if (a.obs.data) puf_copy(&a.obs, &input, stream);
    mix<false><<<batch, 256, 0, stream>>>(w, input.data, a.features.data, nullptr, batch);
    puf_mm(&a.features, &w.proj, &a.out, stream);
    return a.out;
}

static void backward(void* ptr, void* acts, Prec grad, cudaStream_t stream) {
    auto& w = *(Weights*)ptr;
    auto& a = *(Buffers*)acts;
    int blocks = a.partial.shape[0];
    puf_mm_tn(&grad, &a.features, &a.grad.proj, stream);
    puf_mm_nn(&grad, &w.proj, &a.upstream, stream);
    mix<true><<<blocks, 256, 0, stream>>>(w, a.obs.data, a.upstream.data, a.partial.data, grad.shape[0]);
    reduce<<<grid_size(count), BLOCK_SIZE, 0, stream>>>(a.grad.embed.data, a.partial.data, blocks);
}

static void configure(Encoder* enc) {
    if (enc->in_dim != FPT_OBS || enc->out_dim % 32)
        throw std::runtime_error("spatial_mixer requires strict Mario observations and hidden_size divisible by 32");
    fprintf(stderr, "mario_sim: using spatial_mixer (%dx%dx%d features=%d hidden=%d)\n",
        MIX_H, MIX_W, MIX_C, width, enc->out_dim);
    enc->forward = forward;
    enc->backward = backward;
    enc->init_weights = init;
    enc->reg_params = register_weights;
    enc->reg_train = train;
    enc->reg_rollout = rollout;
    enc->create_weights = create_weights;
    enc->activation_size = sizeof(Buffers);
}
} // namespace mario_mixer
