// The two kernels of MANTISSA_HEAD2 run on the CPU against dense_tc's order of operations (a trial, not a test of the
// project): cuda_on_cpu.hpp is tests/cuda_on_cpu.hpp of PR 241, head2_cpu.cuh is src/kernels/cuda/head2.cuh with
// `extern __shared__ uint4 smem[];` made `uint4* smem = cpu_shared;`.
#include "cuda_on_cpu.hpp"
static uint4 make_uint4(uint32_t a,uint32_t b,uint32_t c,uint32_t d){return {a,b,c,d};}
static float2 make_float2(float a,float b){return {a,b};}
template<class T> static T __shfl_sync(unsigned, T v, int l){ return warp_get(v, l & 31);}
static int __clz(int v){return std::countl_zero((uint32_t)v);}
static int __ffs(int v){return v? std::countr_zero((uint32_t)v)+1:0;}
static int __float_as_int(float f){return std::bit_cast<int>(f);}
static unsigned long long atomicAdd(unsigned long long*p,unsigned long long v){return std::atomic_ref<unsigned long long>(*p).fetch_add(v);}
static int atomicAdd(int*p,int v){return std::atomic_ref<int>(*p).fetch_add(v);}
#include "strata/kernels/head2.hpp"
#define STRATA_PDL_ENTRY()
#include "head2_cpu.cuh"
using namespace strata::kernels;
static float hf(uint16_t h){return __half2float(__half{h});}
int main(){
  const int R=32*20, NC=3; std::mt19937 rng(5);
  std::vector<uint4> store(R*105), tiles(R*105);
  uint8_t* g=(uint8_t*)store.data();
  std::normal_distribution<float> nd;
  for(int r=0;r<R;++r)for(int s=0;s<8;++s){uint8_t*b=g+r*1680+210*s; memset(b,0,210);
    for(int k=0;k<16;++k) ((int8_t*)(b+192))[k]=(int8_t)(rng()%100+28)*(rng()%2?1:-1);
    uint16_t d=(uint16_t)(0x1400+rng()%0x400); memcpy(b+208,&d,2);
    for(int j=0;j<256;++j){int q=(int)std::lround(nd(rng)*14)+32; q=std::clamp(q,0,63);
      // Q6_K: 128 values share 64 bytes of ql and 32 of qh
      int n=j/128,v=j%128,i=v/32,o=v%32;
      b[64*n+32*(i&1)+o]|=(q&15)<<(4*(i>>1)); b[128+32*n+o]|=(q>>4)<<(2*i);} }
  std::vector<uint8_t> x(NC*64*36);
  for(int k=0;k<NC*64;++k){uint16_t d=(uint16_t)(0x1c00+rng()%0x800); memcpy(&x[k*36],&d,2); for(int o=0;o<32;++o) x[k*36+4+o]=(uint8_t)(int8_t)std::clamp((int)(nd(rng)*40),-127,127);}
  // the reference: dense_tc's tiled order
  std::vector<float> ref(R*NC), approx(R*NC);
  for(int c=0;c<NC;++c)for(int r=0;r<R;++r){ float w[8]; double truth=0;
    for(int wp=0;wp<8;++wp){int hb=wp&3,sbi=hb>>1,n=hb&1; float acc=0;
      for(int ch=wp>>2;ch<4;ch+=2){const uint8_t*b=g+r*1680+(2*ch+sbi)*210; float part=0; 
        for(int i=0;i<4;++i){const uint8_t*xb=&x[(c*64+16*ch+4*hb+i)*36]; int e[2]={0,0};
          for(int o=0;o<32;++o){int q=((b[64*n+32*(i&1)+o]>>(4*(i>>1)))&15)|(((b[128+32*n+o]>>(2*i))&3)<<4); e[o>>4]+=(q-32)*(int8_t)xb[4+o];}
          int I=((int8_t*)(b+192))[8*n+2*i]*e[0]+((int8_t*)(b+192))[8*n+2*i+1]*e[1];
          uint16_t dh;memcpy(&dh,xb,2); part=std::fmaf(hf(dh),(float)I,part);}
        uint16_t dw;memcpy(&dw,b+208,2); acc=std::fmaf(hf(dw),part,acc);} w[wp]=acc;}
    ref[c*R+r]=((w[0]+w[4])+(w[1]+w[5]))+((w[2]+w[6])+(w[3]+w[7]));}
  float mx=0; for(float f:ref) mx=std::max(mx,std::fabs(f)); printf("largest %g\n",mx);
  memcpy(tiles.data(),store.data(),store.size()*16);
  launch(R/32,1,256,[&]{head2_layout_kernel(tiles.data(),tiles.data());});
  std::vector<uint32_t> count(8*1024+4,0); std::vector<float> y(R*NC,7.f), bias(R,0.f); for(int i=0;i<R;i+=7) bias[i]=-100.f; bias[33]=100.f;
  for(int want:{16,64,R}) for(int rep=0;rep<2;++rep){
    launch(2,1,256,[&]{head2_rough_kernel<NC>(tiles.data(),(const H2Block*)x.data(),y.data(),R,rep?bias.data():nullptr,count.data());});
    if(want==16&&!rep){double e=0,s=0;for(int i=0;i<R*NC;++i){e+=pow(y[i]-ref[i],2);s+=pow(ref[i],2);}printf("rough error / spread %.3f\n",sqrt(e/s));}
    launch(2,1,256,[&]{head2_exact_kernel(tiles.data(),(const H2Block*)x.data(),y.data(),R,NC,rep?bias.data():nullptr,want,count.data());});
    int kept=0,bad=0; for(int i=0;i<R*NC;++i) if(y[i]!=-INFINITY){++kept; bad+=std::bit_cast<int>(y[i])!=std::bit_cast<int>(ref[i]);}
    uint32_t left=0; for(uint32_t v:count) left+=v;
    unsigned long long out[24]={}; blockDim={1024,1};
    launch(NC,1,1024,[&]{head2_check_kernel(y.data(),ref.data(),R,rep?bias.data():nullptr,out);});
    printf("want %d bias %d: kept %d of %d (33 kept: %d), other bits %d, counts left %u, check %llu %llu %llu %llu\n",want,rep,kept,R*NC,(int)(y[33]!=-INFINITY),bad,left,out[0],out[1],out[2],out[3]);
    printf("  first lost below 2^i:"); for(int i=0;i<20;++i) printf(" %llu",out[4+i]); puts("");
  }
}
