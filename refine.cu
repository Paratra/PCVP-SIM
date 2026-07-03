// Floating-point type is prepended by pcvp.py. Both versions use
// double-precision sums. The last two dimensions enumerate y and x.
extern "C" __global__ void shift_all(
    const Vec* src, const Vec* ramps, Vec* dst, int n, int copies) {
    const int p = blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=n*n) return;
    const int j = blockIdx.y;
    const Vec v = src[(j/copies)*n*n+p];
    const Vec r = ramps[2*j*n+p/n];
    const Vec s = ramps[(2*j+1)*n+p%n];
    const Real a = r.x*s.x-r.y*s.y;
    const Real b = r.x*s.y+r.y*s.x;
    Vec w;
    w.x = v.x*a-v.y*b;
    w.y = v.x*b+v.y*a;
    dst[j*n*n+p] = w;
}

extern "C" __global__ void project(
    const Vec* u, const Vec* y, const Real* weight, double* partial,
    int size, int copies) {
    const int t = threadIdx.x, j = blockIdx.y;
    const int base = (j/copies)*size;
    double xx=0, yy=0, xy_re=0, xy_im=0, count=0;
    #pragma unroll
    for(int b=0; b<4; ++b) {
        int p = (blockIdx.x*4+b)*blockDim.x+t;
        if (p>=size) break;
        const double w = weight[p];
        if (w==0) continue;
        const Vec a = u[base+p], v = y[j*size+p];
        if ((a.x==0 && a.y==0) || (v.x==0 && v.y==0)) continue;
        xx += w*(a.x*a.x+a.y*a.y);
        yy += w*(v.x*v.x+v.y*v.y);
        xy_re += w*(a.x*v.x+a.y*v.y);
        xy_im += w*(a.x*v.y-a.y*v.x);
        count += 1;
    }
    for(int k=16;k>0;k/=2) {
        xx+=__shfl_down_sync(0xffffffff,xx,k);
        yy+=__shfl_down_sync(0xffffffff,yy,k);
        xy_re+=__shfl_down_sync(0xffffffff,xy_re,k);
        xy_im+=__shfl_down_sync(0xffffffff,xy_im,k);
        count+=__shfl_down_sync(0xffffffff,count,k);
    }
    if ((t&31)==0) {
        int i = (j*gridDim.x+blockIdx.x)*(blockDim.x/32)+t/32;
        int total = gridDim.y*gridDim.x*(blockDim.x/32);
        partial[i] = xx;
        partial[i+total] = yy;
        partial[i+2*total] = xy_re;
        partial[i+3*total] = xy_im;
        partial[i+4*total] = count;
    }
}
