// bash build.sh mario_sim --test-mixer && build/test_mario_mixer
#include "../../src/pufferl.cu"

int main() {
    using namespace mario_mixer;
    constexpr int B = 8, H = 32;
    cublas_init_stream(0);
    Encoder enc{.in_dim = FPT_OBS, .out_dim = H};
    configure(&enc);
    Allocator params{}, acts{}, grads{};
    Buffers a{};
    auto* w = (mario_mixer::Weights*)create_weights(&enc);
    register_weights(w, &params);
    train(w, &a, &acts, &grads, B);
    Prec input{.shape = {B, FPT_OBS}}, grad{.shape = {B, H}};
    alloc_register(&acts, &input);
    alloc_register(&acts, &grad);
    for (auto* alloc : {&params, &acts, &grads}) alloc_create(alloc);
    assert(params.total_elems == count + H * width && grads.total_elems == params.total_elems);

    std::mt19937 rng(73);
    std::uniform_real_distribution<float> sample(-1, 1);
    std::vector<float> obs(B * FPT_OBS), upstream(B * H), output(B * H);
    for (int b = 0; b < B; ++b)
        for (int i = 0; i < tiles; ++i)
            obs[b * FPT_OBS + FPT_TERRAIN_OFFSET + i] = int(rng() % 32) - 2;
    for (auto& v : upstream) v = sample(rng);
    cudaMemcpy(input.data, obs.data(), obs.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(grad.data, upstream.data(), upstream.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Keep the ReLU masks fixed across both sides of each finite difference.
    std::vector<float> weights(params.total_elems), dw(weights.size());
    for (int i = 0; i < weights.size(); ++i) {
        bool spatial_bias = (i >= br && i < col) || (i >= bc && i < channel);
        weights[i] = spatial_bias ? (i % 5 ? .75f : -.75f) :
            sample(rng) * (i < row || (i >= channel && i < count) ? .5f : i < count ? .08f : .02f);
    }
    cudaMemcpy(params.mem, weights.data(), params.total_bytes, cudaMemcpyHostToDevice);
    auto loss = [&]() {
        Prec out = forward(w, &a, input, 0);
        assert(cudaMemcpy(output.data(), out.data, output.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        double sum = 0;
        for (int i = 0; i < B * H; ++i) sum += (double)output[i] * upstream[i];
        return sum;
    };
    loss();
    backward(w, &a, grad, 0);
    assert(cudaMemcpy(dw.data(), grads.mem, grads.total_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    // Probe large, well-conditioned derivatives in every registered tensor.
    double worst = 0;
    int probes = 0;
    for (int k = 0; k < params.num_regs; ++k) {
        auto* ptr = (float*)*params.regs[k].data_ptr;
        int begin = ptr - (float*)params.mem;
        int end = begin + numel(params.regs[k].shape);
        std::vector<int> indices;
        for (int i = begin; i < end; ++i) indices.push_back(i);
        std::partial_sort(indices.begin(), indices.begin() + 8, indices.end(),
            [&](int i, int j) { return fabs(dw[i]) > fabs(dw[j]); });
        for (int j = 0; j < 8; ++j) {
            int i = indices[j];
            auto set = [&](float delta) {
                float value = weights[i] + delta;
                cudaMemcpy((float*)params.mem + i, &value, sizeof(float), cudaMemcpyHostToDevice);
            };
            constexpr float eps = .0625f;
            set(eps);
            double plus = loss();
            set(-eps);
            double minus = loss();
            set(0);
            double fd = (plus - minus) / (2 * eps);
            double rel = fabs(fd - dw[i]) / fmax(fabs(fd), fabs(dw[i]));
            assert(isfinite(rel));
            if (rel >= 1e-3) fprintf(stderr, "tensor %d index %d fd=%g analytical=%g rel=%g\n", k, i, fd, dw[i], rel);
            worst = fmax(worst, rel);
            ++probes;
        }
    }
    printf("%d FP32 mixer gradient probes, max relative error %.8g\n", probes, worst);
    assert(worst < 1e-3);
}
