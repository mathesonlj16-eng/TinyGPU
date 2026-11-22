#include "llama.h"
#include "ggml-backend.h"
#include <fstream>

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = 256;
    cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    std::ofstream out(argv[2], std::ios::binary);
    int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (llama_token token : {1, 246, 8191, 11111, 247900, 42, 42, 908}) {
        if (llama_decode(ctx, llama_batch_get_one(&token, 1))) return 4;
        const float *logits = llama_get_logits_ith(ctx, -1);
        if (!logits || !out.write(reinterpret_cast<const char *>(logits), vocab * sizeof(float))) return 5;
    }
    out.close();
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return out.fail();
}
