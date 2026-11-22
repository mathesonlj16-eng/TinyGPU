// Launch the exact compiled kernel with unmapped pages adjacent to its buffers.
#include <cuda.h>
#include <algorithm>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>

void check(CUresult r, int line) {
    if (r == CUDA_SUCCESS) return;
    const char *msg = nullptr;
    cuGetErrorString(r, &msg);
    std::fprintf(stderr, "CUDA line %d: %s\n", line, msg);
    std::exit(2);
}
#define CU(call) check((call), __LINE__)
CUdeviceptr guarded(size_t bytes, bool right, CUmemAllocationProp prop) {
    size_t page;
    CU(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size_t mapped = (bytes + page - 1) / page * page;
    CUdeviceptr base;
    CUmemGenericAllocationHandle handle;
    CU(cuMemAddressReserve(&base, mapped + 2*page, page, 0, 0));
    CU(cuMemCreate(&handle, mapped, &prop, 0));
    CU(cuMemMap(base + page, mapped, 0, handle, 0));
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CU(cuMemSetAccess(base + page, mapped, &access, 1));
    CU(cuMemRelease(handle));
    return base + page + (right ? mapped - bytes : 0);
}
int main(int argc, char **argv) {
    if (argc != 5) return 1;
    CU(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    CU(cuDeviceGet(&dev,0));
    CU(cuDevicePrimaryCtxRetain(&ctx,dev));
    CU(cuCtxSetCurrent(ctx));
    CUmodule module;
    CUfunction kernel;
    CU(cuModuleLoad(&module,argv[1]));
    CU(cuModuleGetFunction(&kernel,module,argv[2]));
    bool right = std::atoi(argv[3]) != 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, dev};
    unsigned rows = std::stoul(argv[4]);
    constexpr unsigned blocks = 8;
    constexpr size_t row_bytes = blocks*210;
    auto x=guarded(size_t(rows)*row_bytes,right,prop);
    auto y=guarded(64*36,right,prop);
    auto dst=guarded(rows*4,right,prop);
    // Q6 code zero represents -32. Set per-group scales and half d=1.
    std::vector<unsigned char> weights(size_t(rows)*row_bytes, 0);
    std::vector<float> expected(rows, 0);
    for (unsigned r=0; r<rows; ++r) {
        for (unsigned k=0; k<blocks; ++k) {
            auto q = weights.data() + r*row_bytes + k*210;
            const int scale = 1 + ((r + 3*k) % 11);
            std::fill(q+192,q+208,scale);
            q[209] = 0x3c;
            expected[r] += -32 * 256 * scale * (int(k)+1);
        }
    }
    std::vector<unsigned char> input(64*36,0);
    for (unsigned i=0; i<64; ++i) {
        auto q = input.data()+36*i;
        q[1] = 0x3c;
        std::fill(q+4,q+36,1+i/8);
    }
    CU(cuMemcpyHtoD(x, weights.data(), weights.size()));
    CU(cuMemcpyHtoD(y, input.data(), input.size()));
    CU(cuMemsetD8(dst,0xff,rows*4));
    void *args[]={&x,&y,&dst,&rows};
    CU(cuLaunchKernel(kernel,(rows+1)/2,1,1,32,2,1,0,nullptr,args,nullptr));
    CU(cuCtxSynchronize());
    std::vector<float> result(rows);
    CU(cuMemcpyDtoH(result.data(),dst,rows*4));
    if (result != expected) return 3;
    std::printf("%s boundary passed, all %u rows written\n",right?"upper":"lower",rows);
    CU(cuDevicePrimaryCtxRelease(dev));
}
