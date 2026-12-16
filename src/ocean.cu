// Custom ocean env CUDA. Included by algo.cu.
// Per-env nets live under ocean/<env>/<env>.cu

// Normal(0, std). Used by custom ocean encoders for embeddings.
void puf_normal_init(Prec* dst, float std, ulong seed, cudaStream_t stream) {
    long n = numel(dst->shape);
    assert(n > 0);
    long rand_count = (n % 2 == 0) ? n : n + 1;
    float* buf;
    cudaMalloc(&buf, rand_count * sizeof(float));
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, seed);
    curandGenerateNormal(gen, buf, rand_count, 0.0f, std);
    curandDestroyGenerator(gen);
    cast<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(dst->data, buf, n);
    cudaFree(buf);
}

#include "../ocean/mario_sim/encoder.cu"
#include "../ocean/mario_sim/spatial_mixer.cu"
#include "../ocean/mario_sim/rnd_features.cu"

// train.rnd input features for this env (src/rnd.cu).
static int custom_rnd_input_size(int obs_size) {
    assert(obs_size == FPT_OBS && "train.rnd: unexpected observation size");
    return FPT_RND_INPUTS;
}

static void custom_rnd_features(float* x, const precision_t* obs, int n,
    const int* indices, const float* mean, const float* inv, cudaStream_t stream) {
    long total = (long)n * FPT_RND_INPUTS;
    fpt_rnd_features_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        x, obs, indices, mean, inv, total);
}

// Override encoder vtable when this env has a custom net.
static void create_custom_encoder(Encoder* enc) {
    if(fpt_mixer)mario_mixer::configure(enc);
    else if(fpt_spatial)create_spatial_encoder(enc);
    else create_fpt_encoder(enc);
}

static void create_custom_decoder(Decoder* dec) {
    (void)dec;
}
