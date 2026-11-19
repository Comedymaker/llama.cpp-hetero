#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <future>
#include <functional>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <stdexcept>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace correction_host {
// Exactly one FP32 add per element, in unchanged slab order; no FMA/reduction.
inline bool add_finite(float *y,const float *d,size_t count) {
    size_t i=0; bool finite=true;
#ifdef __aarch64__
    uint32x4_t bad=vdupq_n_u32(0);
    const uint32x4_t exponent=vdupq_n_u32(0x7f800000u);
    for(;i+4<=count;i+=4) {
        const float32x4_t sum=vaddq_f32(vld1q_f32(y+i),vld1q_f32(d+i));
        vst1q_f32(y+i,sum);
        bad=vorrq_u32(bad,vceqq_u32(vandq_u32(vreinterpretq_u32_f32(sum),exponent),exponent));
    }
    finite=vmaxvq_u32(bad)==0;
#endif
    for(;i<count;++i){y[i]+=d[i];finite=std::isfinite(y[i])&&finite;}
    return finite;
}
inline bool add_scalar(float *y,const float *d,size_t count) {
    for(size_t i=0;i<count;++i){y[i]+=d[i];if(!std::isfinite(y[i]))return false;}return true;
}

// One persistent producer, at most one pending job and one active fetch.
// Jobs own their column indices; no stack references escape into this worker.
class Prefetch {
    using Task=std::packaged_task<std::vector<uint8_t>()>;
    std::mutex mu_;std::condition_variable cv_;bool stop_=false,active_=false;
    std::unique_ptr<Task> task_;std::thread worker_;
    void loop(){for(;;){std::unique_ptr<Task> task;{std::unique_lock<std::mutex> l(mu_);cv_.wait(l,[&]{return stop_||bool(task_);});if(!task_&&stop_)return;task=std::move(task_);active_=true;}(*task)();{std::lock_guard<std::mutex> l(mu_);active_=false;}cv_.notify_all();}}
public:
    Prefetch():worker_([this]{loop();}){}
    Prefetch(const Prefetch&)=delete;
    ~Prefetch(){{std::lock_guard<std::mutex> l(mu_);stop_=true;}cv_.notify_one();worker_.join();}
    void drain(){std::unique_lock<std::mutex> l(mu_);cv_.wait(l,[&]{return !active_&&!task_;});}
    template<class F>std::future<std::vector<uint8_t>> submit(F f){
        auto task=std::make_unique<Task>(std::move(f));auto result=task->get_future();
        {std::lock_guard<std::mutex> l(mu_);if(stop_||task_)throw std::runtime_error("prefetch queue busy");task_=std::move(task);}cv_.notify_one();return result;
    }
};
inline bool unit() {
    uint32_t seed=9173123;auto rng=[&]{seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};
#ifdef __aarch64__
    uint64_t saved;asm volatile("mrs %0, fpcr":"=r"(saved));
    struct Restore{uint64_t value;~Restore(){asm volatile("msr fpcr, %0"::"r"(value));}}restore{saved};
#endif
    for(int mode=0;mode<2;++mode){
#ifdef __aarch64__
        uint64_t current=mode?(saved|(1ull<<24)):(saved&~(1ull<<24));asm volatile("msr fpcr, %0"::"r"(current));
#endif
        for(size_t n:{size_t(0),size_t(1),size_t(2),size_t(3),size_t(4),size_t(5),size_t(7),size_t(8),size_t(9),size_t(131072)}){
            std::vector<float>a(n+1),b(n+1),d(n+1);
            for(size_t i=1;i<=n;++i){uint32_t x=rng(),z=rng();x=(x&0x807fffffu)|((x%250u)<<23);z=(z&0x807fffffu)|((z%250u)<<23);std::memcpy(&a[i],&x,4);std::memcpy(&d[i],&z,4);}
            b=a;
            for(int slab=0;slab<8;++slab){bool f=add_scalar(a.data()+1,d.data()+1,n),g=add_finite(b.data()+1,d.data()+1,n);if(f!=g||(f&&std::memcmp(a.data()+1,b.data()+1,n*4)))return false;}
        }
        for(uint32_t special:{0u,0x80000000u,1u,0x80000001u,0x007fffffu,0x7f7fffffu,0xff7fffffu,0x7f800000u,0xff800000u,0x7fc00001u,0x7f800001u}){
            std::vector<float>a(9),b(9),d(9);
            for(auto &v:a)std::memcpy(&v,&special,4);
            d=a;b=a;bool f=add_scalar(a.data(),d.data(),9),g=add_finite(b.data(),d.data(),9);if(f!=g||(f&&std::memcmp(a.data(),b.data(),36)))return false;
        }
    }
    {Prefetch p;for(int i=0;i<100;++i){auto f=p.submit([i]{return std::vector<uint8_t>(16,uint8_t(i));});auto r=f.get();if(r.size()!=16||r[0]!=uint8_t(i))return false;}auto f=p.submit([]()->std::vector<uint8_t>{throw std::runtime_error("test");});try{f.get();return false;}catch(const std::runtime_error&){} }
    std::fprintf(stderr,"PASS correction host: per-slab bitwise finite add, nonfinite/overflow/subnormal, FPCR FTZ modes, bounded prefetch exception propagation\n");return true;
}
}
