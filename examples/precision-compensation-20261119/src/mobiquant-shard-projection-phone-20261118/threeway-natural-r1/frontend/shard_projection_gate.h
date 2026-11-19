#pragma once
#include <algorithm>
#include <array>
#include <numeric>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <future>
#include <string>
#include <thread>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace projection_gate {
static const char *const names[7]={"attn_q","attn_k","attn_v","attn_output","ffn_gate","ffn_up","ffn_down"};
inline float dot(const float *a,const float *b) {
#if defined(__aarch64__)
 float32x4_t p0=vdupq_n_f32(0),p1=p0,p2=p0,p3=p0;
 for(int k=0;k<4096;k+=16){p0=vfmaq_f32(p0,vld1q_f32(a+k),vld1q_f32(b+k));p1=vfmaq_f32(p1,vld1q_f32(a+k+4),vld1q_f32(b+k+4));p2=vfmaq_f32(p2,vld1q_f32(a+k+8),vld1q_f32(b+k+8));p3=vfmaq_f32(p3,vld1q_f32(a+k+12),vld1q_f32(b+k+12));}
 return vaddvq_f32(vaddq_f32(vaddq_f32(p0,p1),vaddq_f32(p2,p3)));
#else
 float s=0;for(int k=0;k<4096;++k)s+=a[k]*b[k];return s;
#endif
}
// For each row, preserve the reference's four NEON accumulators, FMA
// sequence and reduction tree. Reuse one 64-byte weight load across four rows.
inline void dot4(const float *a, const float *b, float out[4]) {
#if defined(__aarch64__)
 float32x4_t accum[4][4]{};
 for (int i=0; i<4096; i+=16) {
  const float32x4_t w0=vld1q_f32(b+i),w1=vld1q_f32(b+i+4),w2=vld1q_f32(b+i+8),w3=vld1q_f32(b+i+12);
  #pragma clang loop unroll(full)
  for (int r=0; r<4; ++r) {
   const float *x=a+4096*r+i;
   accum[r][0]=vfmaq_f32(accum[r][0],vld1q_f32(x),w0);
   accum[r][1]=vfmaq_f32(accum[r][1],vld1q_f32(x+4),w1);
   accum[r][2]=vfmaq_f32(accum[r][2],vld1q_f32(x+8),w2);
   accum[r][3]=vfmaq_f32(accum[r][3],vld1q_f32(x+12),w3);
  }
 }
 for (int r=0; r<4; ++r)
  out[r]=vaddvq_f32(vaddq_f32(vaddq_f32(accum[r][0],accum[r][1]),vaddq_f32(accum[r][2],accum[r][3])));
#else
 for (int r=0; r<4; ++r) out[r]=dot(a+4096*r,b);
#endif
}

struct Model { std::vector<float> weight; float threshold=0; };
struct Runtime {
 struct Slot { Model model[7]; int layer=-1; };
 Slot slots[2];
 std::string directory;
 int active=0;
 std::array<std::array<float,7*32*3>,24> smooth{};
 std::array<bool,24> warmed{};
 std::future<bool> pending;
 bool read_layer(int index,int l) {
  Slot &slot=slots[index];
  slot.layer=-1;
  for(int p=0;p<7;++p){
   std::string path=directory+"/layer"+std::to_string(l)+"."+names[p]+".gatefp32";
   FILE *f=std::fopen(path.c_str(),"rb");if(!f){std::fprintf(stderr,"projection gate open failed: %s\n",path.c_str());return false;}
   char magic[8];uint32_t d[4];float par[2];Model &m=slot.model[p];
   bool ok=std::fread(magic,1,8,f)==8&&std::fread(d,4,4,f)==4&&std::fread(par,4,2,f)==2;
   ok=ok&&!std::memcmp(magic,"ZXGATE3\0",8)&&d[0]==1&&d[1]==unsigned(l)&&d[2]==4096&&d[3]==96&&par[0]==0&&std::isfinite(par[1]);
   if(ok){m.weight.resize(96*4096);ok=std::fread(m.weight.data(),4,m.weight.size(),f)==m.weight.size()&&std::fgetc(f)==EOF;}
   // The launcher's SHA list validates every payload once; dot() also fails
   // closed on nonfinite scores. Recheck the complete header/length on reload.
   std::fclose(f);
   if(!ok){std::fprintf(stderr,"invalid projection gate: %s\n",path.c_str());return false;}m.threshold=par[1];
  }slot.layer=l;return true;
 }
 bool wait_prefetch() {
  if(!pending.valid())return true;
  try { return pending.get(); }
  catch(...) {std::fprintf(stderr,"projection gate prefetch failed\n");return false;}
 }
 bool load(const char *dir) {
  if(!dir||!*dir||!wait_prefetch())return false;
  warmed.fill(false); slots[0].layer=slots[1].layer=-1;active=0;directory=dir;
  if(!read_layer(0,8))return false;
  std::fprintf(stderr,"G35_PROJECTION_DOUBLE_BUFFER slots=2 weight_capacity_bytes=%zu\n",size_t(2)*7*96*4096*sizeof(float));
  return true;
 }
 bool predict(int layer,const float *rows,size_t n,uint8_t *masks,bool diagnostics,bool generation) {
  if(layer<8||layer>=32||!rows||n<1||n>64||!masks)return false;
  // Join before inspecting tags in the slot written by the I/O worker.
  if(!wait_prefetch())return false;
  if(slots[active].layer!=layer) {
   const int other=1-active;
   if(slots[other].layer!=layer&&!read_layer(other,layer))return false;
   active=other;
  }
  const int target=1-active, next=layer==31?8:layer+1;
  if(slots[target].layer!=next) {
   try {
    pending=std::async(std::launch::async,[this,target,next]{return read_layer(target,next);});
   } catch(...) {if(!read_layer(target,next))return false;}
  }
  const auto &current=slots[active];
  std::array<float,7*32*3> score;
  score.fill(-INFINITY);
  std::thread workers[7];bool valid[7]={true,true,true,true,true,true,true};
  for(int p=0;p<7;++p)workers[p]=std::thread([&,p]{
   const auto &w=current.model[p].weight;
   const char *batch4=std::getenv("ZX_GATE_BATCH4");
   if(batch4 && !std::strcmp(batch4,"1")) {
    for(size_t r=0;r<n;r+=4)for(int k=0;k<96;++k) {
      float v[4];
      const size_t count=std::min(size_t(4),n-r);
      const float *wk=w.data()+size_t(k)*4096;
      if(count==4) dot4(rows+r*4096,wk,v);
      else for(size_t j=0;j<count;j++) v[j]=dot(rows+(r+j)*4096,wk);
      for(size_t j=0;j<count;j++) {
       if(!std::isfinite(v[j])){valid[p]=false;return;}
       score[p*96+k]=std::max(score[p*96+k],v[j]);
      }
    }
    return;
   }
   for(size_t r=0;r<n;++r)for(int k=0;k<96;++k){
    float v=dot(rows+r*4096,w.data()+size_t(k)*4096);
    if(!std::isfinite(v)){valid[p]=false;return;}
    score[p*96+k]=std::max(score[p*96+k],v);
   }
  });
  for(auto &w:workers)w.join();for(bool v:valid)if(!v)return false;
  if(generation) {
   auto &prior=smooth[layer-8];
   if(warmed[layer-8]) for(size_t i=0;i<score.size();++i) score[i]=0.7f*prior[i]+0.3f*score[i];
   prior=score;warmed[layer-8]=true;
  }
  std::array<unsigned,7*32*3> rank{};
  std::iota(rank.begin(),rank.end(),0u);
  std::stable_sort(rank.begin(),rank.end(),[&](unsigned a,unsigned b){return score[a]>score[b];});
  std::fill(masks,masks+7*32,uint8_t(0));
  constexpr uint64_t small=4096ull*4096/32, large=4096ull*11008/32;
  constexpr uint64_t total=32*(4*small+3*large);
  uint64_t left=total/2, stage[3]={};
  const char *levels=std::getenv("ZX_NATURAL_RESIDUAL_LEVELS");
  if(!levels || (std::strcmp(levels,"2") && std::strcmp(levels,"3"))) return false;
  const bool two=levels[0]=='2';
  for(unsigned idx:rank){
   if (two && idx % 3u == 2u) continue;
   const uint64_t cost=idx/96<4?small:large;
   if(cost>left)continue;
   left-=cost;masks[idx/3]|=uint8_t(1u<<(idx%3));stage[idx%3]+=cost;
  }
  std::fprintf(stderr,"ZXGATE3 phase=%s layer=%d rows=%zu weights=%llu s1=%llu s2=%llu s3=%llu bits=%.9f\n",
     generation?"generation":"prompt",layer,n,(unsigned long long)total,
     (unsigned long long)stage[0],(unsigned long long)stage[1],(unsigned long long)stage[2],
     2.0+2.0*double(total/2-left)/double(total));
  (void)diagnostics;
  return true;
 }
};
}
