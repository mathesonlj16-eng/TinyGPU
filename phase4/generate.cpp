#include "llama.h"
#include "ggml-backend.h"
#include <nvtx3/nvToolsExt.h>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
static double thread_ms() {
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
    return 1000.0*t.tv_sec + t.tv_nsec/1e6;
}
struct Step { int id; double elapsed, sample, cpu, wait; bool eog; };

static void generate(llama_model *model, bool gpu, const std::string &name,
                     const std::string &prompt, int count, bool diagnostic) {
    const auto *vocab=llama_model_get_vocab(model);
    std::vector<llama_token> input(256);
    int n=llama_tokenize(vocab,prompt.data(),prompt.size(),input.data(),input.size(),true,false);
    if(n<=0) throw std::runtime_error("prompt tokenization");
    auto *chain=llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain,llama_sampler_init_greedy());
    llama_sampler_seq_config seq{0,chain};
    auto cp=llama_context_default_params();
    cp.n_ctx=512; cp.n_batch=256; cp.n_ubatch=128; cp.n_threads=cp.n_threads_batch=8;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if(gpu) { cp.samplers=&seq; cp.n_samplers=1; }
    auto *ctx=llama_init_from_model(model,cp);
    if(!ctx) throw std::runtime_error("context initialization");
    std::vector<Step> steps;
    steps.reserve(count);
    std::string output;
    output.reserve(count*32);
    auto label=name+"-"+std::to_string(count);
    nvtxRangePushA(label.c_str());
    auto start=Clock::now();
    llama_token token=0;
    for(int i=0;i<count;++i) {
        auto begin=Clock::now();
        auto batch=i==0 ? llama_batch_get_one(input.data(),n) : llama_batch_get_one(&token,1);
        if(llama_decode(ctx,batch)) throw std::runtime_error("decode");
        auto decoded=Clock::now();
        if(diagnostic) llama_synchronize(ctx);
        auto ready=Clock::now();
        double cpu=thread_ms();
        token=llama_sampler_sample(chain,ctx,-1);
        cpu=thread_ms()-cpu;
        auto sampled=Clock::now();
        if(token<0) throw std::runtime_error("sample");
        char piece[4096];
        int len=llama_token_to_piece(vocab,token,piece,sizeof(piece),0,true);
        if(len<0) throw std::runtime_error("token piece");
        output.append(piece,len);
        bool eog=llama_vocab_is_eog(vocab,token);
        steps.push_back({token,ms(begin,Clock::now()),ms(ready,sampled),cpu,ms(decoded,ready),eog});
        if(eog) break;
    }
    auto end=Clock::now();
    nvtxRangePop();
    std::cout<<"case,step,id,token_ms,sample_wall_ms,sample_thread_ms,explicit_wait_ms,eog,prompt_tokens,total_ms\n";
    for(size_t i=0;i<steps.size();++i) {
        auto &r=steps[i];
        std::cout<<label<<','<<i<<','<<r.id<<','<<r.elapsed<<','<<r.sample<<','<<r.cpu<<','<<r.wait<<','<<r.eog<<','<<n<<','<<ms(start,end)<<'\n';
    }
    std::ofstream(label+".txt",std::ios::binary)<<output;
    llama_free(ctx); llama_sampler_free(chain);
}
int main(int argc,char **argv) {
    if(argc!=4) return 1;
    llama_log_set([](ggml_log_level level,const char *message,void *) {
        if(level != GGML_LOG_LEVEL_DEBUG) std::fputs(message,stderr);
    },nullptr);
    ggml_backend_load_all(); llama_backend_init();
    auto mp=llama_model_default_params(); mp.n_gpu_layers=999;
    auto *model=llama_model_load_from_file(argv[1],mp);
    if(!model) return 2;
    bool gpu=std::string(argv[2])=="gpu", diagnostic=std::string(argv[3])=="sync";
    for(int n : {32,160}) {
        generate(model,gpu,"story","Chapter One\n\nThe lighthouse keeper opened the old logbook. On the first page, someone had written",n,diagnostic);
        generate(model,gpu,"science","A practical introduction to astronomy\n\nThe motion of the planets can be understood by starting with",n,diagnostic);
    }
    llama_model_free(model); llama_backend_free();
}
