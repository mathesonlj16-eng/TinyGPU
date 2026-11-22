#include <cuda.h>
#include <cstdio>
#include <cstdlib>
static void check(CUresult r) {
    if (r != CUDA_SUCCESS) { const char *s; cuGetErrorString(r,&s); std::fprintf(stderr,"%s\n",s); std::exit(1); }
}
int main(int argc,char **argv) {
    if(argc!=3) return 2;
    check(cuInit(0));
    CUdevice dev; CUcontext ctx; CUmodule mod; CUfunction f;
    check(cuDeviceGet(&dev,0)); check(cuDevicePrimaryCtxRetain(&ctx,dev)); check(cuCtxSetCurrent(ctx));
    check(cuModuleLoad(&mod,argv[1])); check(cuModuleGetFunction(&f,mod,argv[2]));
    int regs,shared,local,blocks,threads;
    check(cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,f));
    check(cuFuncGetAttribute(&shared,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,f));
    check(cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,f));
    check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,f,64,0));
    check(cuDeviceGetAttribute(&threads,CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,dev));
    std::printf("regs/thread=%d shared_B/block=%d local_B/thread=%d active_blocks/SM_limit=%d resident_warps_limit=%d/%d\n",
                regs,shared,local,blocks,2*blocks,threads/32);
    check(cuDevicePrimaryCtxRelease(dev));
}
