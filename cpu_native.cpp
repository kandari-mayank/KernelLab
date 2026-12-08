// Row-major FP32 GEMM; independent output tiles avoid OpenMP write races.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
#include <omp.h>

extern "C" int kl_threads() { return omp_get_num_procs(); }
extern "C" int kl_isa() {
    __builtin_cpu_init();
    return (!!__builtin_cpu_supports("avx2")) |
           ((!!__builtin_cpu_supports("fma")) << 1) |
           ((!!__builtin_cpu_supports("avx512f")) << 2);
}
extern "C" int kl_gemm(const float* a, const float* b, float* c,
                      int m, int n, int k, int tile, int threads, int naive) {
    if (!a || !b || !c || m<=0 || n<=0 || k<=0 || tile<=0 ||
        threads<=0 || threads>kl_threads()) return -1;
    if (naive) {
        for (int i=0;i<m;++i) for(int j=0;j<n;++j) {
            float sum=0;
            for(int p=0;p<k;++p) sum+=a[size_t(i)*k+p]*b[size_t(p)*n+j];
            c[size_t(i)*n+j]=sum;
        }
        return 0;
    }
    omp_set_dynamic(0);
    #pragma omp parallel for collapse(2) schedule(static) num_threads(threads) if(threads>1)
    for(int ii=0;ii<m;ii+=tile) for(int jj=0;jj<n;jj+=tile) {
        const int im=std::min(ii+tile,m), jn=std::min(jj+tile,n);
        for(int i=ii;i<im;++i) for(int j=jj;j<jn;++j) c[size_t(i)*n+j]=0;
        for(int kk=0;kk<k;kk+=tile) {
            const int pk=std::min(kk+tile,k);
            for(int i=ii;i<im;++i) for(int p=kk;p<pk;++p) {
                const float av=a[size_t(i)*k+p];
                #pragma omp simd
                for(int j=jj;j<jn;++j) c[size_t(i)*n+j]+=av*b[size_t(p)*n+j];
            }
        }
    }
    return 0;
}
extern "C" double kl_time(const float* a,const float* b,float* c,int m,int n,int k,
                          int tile,int threads,int naive,int repeats) {
    if(repeats<=0) return -1;
    auto start=std::chrono::steady_clock::now();
    for(int r=0;r<repeats;++r)
        if(kl_gemm(a,b,c,m,n,k,tile,threads,naive)) return -1;
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/repeats;
}
#ifdef KERNELLAB_MAIN
int main() {
    std::cout<<"logical CPUs="<<kl_threads()<<" ISA mask (AVX2,FMA,AVX512F)="<<kl_isa()<<"\n";
    const int m=33,n=67,k=49;
    std::vector<float>a(m*k),b(k*n),c(m*n);
    for(size_t i=0;i<a.size();++i)a[i]=float(int(i%17)-8)/17;
    for(size_t i=0;i<b.size();++i)b[i]=float(int(i%13)-6)/13;
    for(int naive: {0,1}) for(int tile:{16,32,64,128}) for(int t:{1,2}) {
        if(t>kl_threads())continue;
        if(kl_gemm(a.data(),b.data(),c.data(),m,n,k,tile,t,naive))return 2;
        for(int i=0;i<m;++i)for(int j=0;j<n;++j){
            double ref=0;for(int p=0;p<k;++p)ref+=double(a[i*k+p])*b[p*n+j];
            if(!std::isfinite(c[i*n+j]) || std::abs(c[i*n+j]-ref)>5e-4+1e-4*std::abs(ref))return 3;
        }
    }
    std::cout<<"PASS standalone FP64-reference self-test\n";
}
#endif
