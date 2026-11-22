#include "gguf.h"
#include "ggml.h"
#include <cstdio>
#include <cstring>
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    ggml_context *meta = nullptr;
    auto *g = gguf_init_from_file(argv[1], {true, &meta});
    if (!g) return 2;
    printf("output.weight index %lld\n", (long long)gguf_find_tensor(g, "output.weight"));
    for (auto *t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta,t)) {
        if (t->ne[1] == 248320 || !strcmp(t->name,"output.weight"))
            printf("%s %s %lld x %lld\n", t->name, ggml_type_name(t->type), (long long)t->ne[0], (long long)t->ne[1]);
    }
    gguf_free(g);
    ggml_free(meta);
}
