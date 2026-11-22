// Launch the exact compiled kernel with unmapped pages adjacent to its buffers.
#include <cuda.h>
#include <algorithm>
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
    if (argc != 4) return 1;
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
    unsigned k=2048, rows=248320, xrow=8, yrow=64, xchannel=xrow*rows, zero=0;
    auto x=guarded(size_t(xchannel)*210,right,prop);
    auto y=guarded(yrow*36,right,prop);
    auto dst=guarded(rows*4,right,prop);
    CU(cuMemsetD8(x,0,size_t(xchannel)*210));
    CU(cuMemsetD8(y,0,yrow*36));
    CU(cuMemsetD8(dst,0xff,rows*4));
    unsigned triple_zero[3]{}, ratio[3]{1,0,1};
    alignas(8) unsigned char fusion[80]{};
    CUdeviceptr ids=0;
    void *args[]={&x,&y,&ids,fusion,&dst,&k,triple_zero,&xrow,&yrow,&rows,ratio,
                  &xchannel,&yrow,&rows,ratio,&xchannel,&yrow,&rows,&zero};
    CU(cuLaunchKernel(kernel,rows,1,1,32,4,1,0,nullptr,args,nullptr));
    CU(cuCtxSynchronize());
    std::vector<float> result(rows);
    CU(cuMemcpyDtoH(result.data(),dst,rows*4));
    if (!std::all_of(result.begin(),result.end(),[](float v){return v==0.0f;})) return 3;
    std::printf("%s boundary passed, all %u rows written\n",right?"upper":"lower",rows);
    CU(cuDevicePrimaryCtxRelease(dev));
}
