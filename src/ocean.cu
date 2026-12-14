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
#include "../ocean/mario_sim/rnd_features.cu"

// train.rnd input features for this env (src/rnd.cu).
static int custom_rnd_input_size(int obs_size) { return fpt_rnd_input_size(obs_size); }
static void custom_rnd_features(float* x, const precision_t* obs, int n, cudaStream_t stream) {
    fpt_rnd_features(x, obs, n, stream);
}

// Override encoder vtable when this env has a custom net.
static void create_custom_encoder(Encoder* enc) {
    if(fpt_spatial)create_spatial_encoder(enc);
    else create_fpt_encoder(enc);
}

static void create_custom_decoder(Decoder* dec) {
    (void)dec;
}
