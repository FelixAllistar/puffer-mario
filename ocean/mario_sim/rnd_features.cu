// Flat semantic expansion shared by observation statistics and both networks.
enum {
    FPT_RND_ENTITY = FPT_ENTITY_FEATURES - 1 + FPT_ENTITY_TYPES,
    FPT_RND_TERRAIN = FPT_GRID_CELLS * FPT_TERRAIN_CHANNELS,
    FPT_RND_INPUTS = FPT_PLAYER_FEATURES + FPT_RND_TERRAIN
        + FPT_ENTITY_COUNT * FPT_RND_ENTITY
};

__device__ float fpt_rnd_raw(const precision_t* o, int d) {
    if (d < FPT_PLAYER_FEATURES) {
        return to_float(o[d]);
    }
    d -= FPT_PLAYER_FEATURES;
    if (d < FPT_RND_TERRAIN) {
        int cell = d / FPT_TERRAIN_CHANNELS;
        return fpt_terrain_feature((int)to_float(o[FPT_TERRAIN_OFFSET + cell]),
            d % FPT_TERRAIN_CHANNELS, cell, to_float(o[FPT_P_GRID_DX]),
            to_float(o[FPT_P_ANCHOR_Y]), to_float(o[FPT_P_SCROLL_FRACTION]));
    }
    d -= FPT_RND_TERRAIN;
    int k = d / FPT_RND_ENTITY, f = d % FPT_RND_ENTITY;
    const precision_t* e = o + FPT_ENTITY_OFFSET + k * FPT_ENTITY_FEATURES;
    int type = (int)to_float(e[FPT_E_TYPE]);
    if (type <= 0 || type >= FPT_ENTITY_TYPES) {
        return 0.f;
    }
    return f < FPT_ENTITY_FEATURES - 1 ? to_float(e[1 + f])
        : (float)(f - (FPT_ENTITY_FEATURES - 1) == type);
}

__global__ void fpt_rnd_features_kernel(float* x, const precision_t* obs,
    const int* indices, const float* mean, const float* inv, long total) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    int b = i / FPT_RND_INPUTS, d = i % FPT_RND_INPUTS;
    long row = indices ? indices[b] : b;
    float v = fpt_rnd_raw(obs + row * FPT_OBS, d);
    x[i] = fminf(fmaxf((v - mean[d]) * inv[d], -5.f), 5.f);
}
