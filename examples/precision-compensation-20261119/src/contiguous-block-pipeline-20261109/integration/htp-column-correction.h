#pragma once
#include "timing.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

class htp_column_correction_runner {
    struct Graph {
        ggml_context *ctx=nullptr; ggml_backend_buffer_t buffer=nullptr;
        ggml_tensor *w[4]{}, *x[4]{}, *y[4]{}; ggml_cgraph *graph=nullptr;
        size_t bytes=0; uint64_t used=0;
    };
    using Key=std::tuple<int,int,int>;
    static constexpr size_t context_bytes=2*1024*1024;
    static constexpr size_t cache_limit=22*1024*1024;
    // Extra room for backend alignment and metadata beyond tensor sizes.
    static constexpr size_t slack=1024*1024;
    ggml_backend_t backend_=nullptr;
    std::map<Key,Graph> graphs_;
    std::array<std::vector<float>,4> xp_;
    size_t allocated_=0,peak_=0,hits_=0,misses_=0;
    uint64_t submissions_=0;
    uint64_t tick_=0;
    using register_fn=int (*)(void *,size_t,uint32_t,uint32_t);
    using unregister_fn=void (*)(void *);
    register_fn register_=nullptr; unregister_fn unregister_=nullptr;
    static size_t estimate(int n,int mp,int count) {
        return context_bytes+slack+size_t(count)*(size_t(64)*(n/32)*18+size_t(mp)*64*4+size_t(mp)*n*4);
    }
    void erase(std::map<Key,Graph>::iterator it) noexcept {
        ggml_backend_synchronize(backend_);
        if(it->second.buffer) ggml_backend_buffer_free(it->second.buffer);
        if(it->second.ctx) ggml_free(it->second.ctx);
        allocated_-=it->second.bytes+context_bytes; graphs_.erase(it);
    }
    void clear() noexcept { while(!graphs_.empty()) erase(graphs_.begin()); }
    Graph &graph(int n,int mp,int count) {
        Key key{n,mp,count}; auto it=graphs_.find(key);
        if(it!=graphs_.end()) { ++hits_; it->second.used=++tick_; return it->second; }
        ++misses_; const size_t reserve=estimate(n,mp,count);
        if(reserve>cache_limit) throw std::runtime_error("column bundle exceeds cache reservation");
        while(!graphs_.empty() && (graphs_.size()>=3 || allocated_+reserve>cache_limit)) {
            auto victim=graphs_.begin();
            for(auto p=graphs_.begin();p!=graphs_.end();++p) if(p->second.used<victim->second.used) victim=p;
            erase(victim);
        }
        Graph g;
        try {
            g.ctx=ggml_init({context_bytes,nullptr,true}); if(!g.ctx) throw std::runtime_error("column context allocation failed");
            g.graph=ggml_new_graph_custom(g.ctx,128,false);
            for(int i=0;i<count;++i) {
                g.w[i]=ggml_new_tensor_2d(g.ctx,GGML_TYPE_Q4_0,64,n);
                g.x[i]=ggml_new_tensor_2d(g.ctx,GGML_TYPE_F32,64,mp);
                g.y[i]=ggml_mul_mat(g.ctx,g.w[i],g.x[i]);
                if(!ggml_backend_dev_supports_op(ggml_backend_get_device(backend_),g.y[i])) throw std::runtime_error("column shape unsupported");
                ggml_build_forward_expand(g.graph,g.y[i]);
            }
            g.buffer=ggml_backend_alloc_ctx_tensors(g.ctx,backend_); if(!g.buffer) throw std::runtime_error("column buffer allocation failed");
            g.bytes=ggml_backend_buffer_get_size(g.buffer);
            if(g.bytes+context_bytes>reserve || allocated_+g.bytes+context_bytes>cache_limit) throw std::runtime_error("column graph exceeds cache reservation");
            g.used=++tick_; auto inserted=graphs_.emplace(key,g);
            allocated_+=g.bytes+context_bytes; peak_=std::max(peak_,allocated_);
            std::fprintf(stderr,"column cache n=%d mpad=%d count=%d buffer=%zu live_with_context=%zu peak_with_context=%zu hits=%zu misses=%zu\n",n,mp,count,g.bytes,allocated_,peak_,hits_,misses_);
            return inserted.first->second;
        } catch(...) { if(g.buffer) ggml_backend_buffer_free(g.buffer); if(g.ctx) ggml_free(g.ctx); throw; }
    }
public:
    const char *phase="prompt";
    htp_column_correction_runner() {
        register_=reinterpret_cast<register_fn>(dlsym(RTLD_DEFAULT,"ggml_hexagon_dcrcol_register"));
        unregister_=reinterpret_cast<unregister_fn>(dlsym(RTLD_DEFAULT,"ggml_hexagon_dcrcol_unregister"));
        if(!register_||!unregister_) throw std::runtime_error("DCRCOL backend unavailable; refusing fallback");
        auto d=ggml_backend_dev_by_name("HTP0"); if(!d) throw std::runtime_error("HTP0 missing");
        backend_=ggml_backend_dev_init(d,nullptr); if(!backend_) throw std::runtime_error("HTP0 init failed");
        for(auto &x:xp_) x.reserve(128*64);
    }
    htp_column_correction_runner(const htp_column_correction_runner&)=delete;
    ~htp_column_correction_runner() { std::fprintf(stderr,"column cache hits=%zu misses=%zu live_with_context=%zu peak_with_context=%zu input_capacity=%zu\n",hits_,misses_,allocated_,peak_,size_t(4)*128*64*sizeof(float)); clear(); if(backend_) ggml_backend_free(backend_); }
    size_t peak_bytes() const { return peak_; }
    uint64_t submissions() const { return submissions_; }
    // Each raw is 64 compressed columns, each x is [m][64]. Outputs are
    // independent; the caller must accumulate them in original slab order.
    // Count 3 and oversized count 4 are split into bounded 2/1 submissions.
    void run_bundle(std::vector<uint8_t> *const *raw,const float *const *x,int n,int m,float *const *out,size_t count) {
        if(!raw||!x||!out||count<1||count>4||m<1||m>128||(n!=32&&n!=1024&&n!=4096&&n!=14336)) throw std::invalid_argument("column bundle invalid shape");
        const size_t bytes=size_t(64)*(n/32)*18;
        for(size_t i=0;i<count;++i) if(!raw[i]||!x[i]||!out[i]||raw[i]->size()!=bytes) throw std::invalid_argument("column bundle invalid input");
        const int mp=((m+31)/32)*32;
        for(size_t offset=0;offset<count;) {
            size_t left=count-offset; int k=(left>=4 && estimate(n,mp,4)<=cache_limit)?4:(left>=2?2:1);
            auto b=ggml_time_us(); auto &g=graph(n,mp,k); timing.record(phase,"correction_graph_prep",b,ggml_time_us(),false,false);
            b=ggml_time_us();
            for(int i=0;i<k;++i) { auto &xp=xp_[i]; xp.resize(size_t(mp)*64); std::memcpy(xp.data(),x[offset+i],size_t(m)*64*sizeof(float)); std::fill(xp.begin()+size_t(m)*64,xp.end(),0.0f); }
            timing.record(phase,"correction_input_prep",b,ggml_time_us(),false,false);
            b=ggml_time_us();
            for(int i=0;i<k;++i) {
                auto &r=*raw[offset+i];
                if(register_(r.data(),r.size(),uint32_t(n),64)!=0) throw std::runtime_error("column registration failed");
                try { ggml_backend_tensor_set(g.w[i],r.data(),0,r.size()); } catch(...) { unregister_(r.data()); throw; }
                unregister_(r.data()); ggml_backend_tensor_set(g.x[i],xp_[i].data(),0,xp_[i].size()*sizeof(float));
            }
            timing.record(phase,"copy",b,ggml_time_us());
            b=ggml_time_us(); ++submissions_; if(ggml_backend_graph_compute(backend_,g.graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("column graph failed"); ggml_backend_synchronize(backend_);
            timing.record(phase,"correction_execute",b,ggml_time_us());
            b=ggml_time_us(); for(int i=0;i<k;++i) ggml_backend_tensor_get(g.y[i],out[offset+i],0,size_t(m)*n*sizeof(float));
            timing.record(phase,"correction_readback",b,ggml_time_us()); timing.record(phase,"correction_host_output",b,ggml_time_us(),false,false);
            offset+=size_t(k);
        }
    }
    void run(std::vector<uint8_t> &raw,const float *x,int n,int m,float *out) {
        std::vector<uint8_t> *r[]={&raw}; const float *xs[]={x}; float *ys[]={out}; run_bundle(r,xs,n,m,ys,1);
    }
};
