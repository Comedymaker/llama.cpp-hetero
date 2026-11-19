#pragma once
#include "manifest.h"
#include "htp-column-correction.h"
#include "selection.h"
#include "block-residual-io.h"
#include "host-work.h"
#include <array>
#include <atomic>
#include <cstdlib>
#include <future>
#include <memory>
#include <string>
#include <unordered_map>

struct DynamicTailCallback {
    struct Validated { explicit Validated(const std::string& d){validate_column_manifest(d);} } validated;
    htp_column_correction_runner runner;
    dynamic_tail::ResidualIO io;
    correction_host::Prefetch prefetch;
    std::vector<float> activations,output,input_check;
    std::array<std::vector<uint8_t>,4> raw_workspace;
    std::array<std::vector<float>,4> input_workspace,delta_workspace;
    struct Matrix {uint64_t id;dynamic_tail::Format f;shared_columns::Split split;};
    std::unordered_map<std::string,Matrix> matrices;
    using pre_setter=void (*)(ggml_backend_sched_eval_callback,void*);
    pre_setter set_pre=nullptr;
    size_t bundle_size=4;
    std::atomic<bool> failed{false};
    const std::thread::id owner_thread=std::this_thread::get_id();
    bool generation=false,enabled=true,first_prefetch=true,check_early_input=true,pre_ready=false;
    int64_t base_begin=0;
    ggml_tensor *prepared_tensor=nullptr;
    shared_columns::Selection prepared_selection;
    std::future<std::vector<uint8_t>> first_future;
    uint64_t calls=0,selected=0,generation_calls=0,generation_selected=0,gemms=0,generation_gemms=0;
    uint64_t pre_calls=0,generation_pre_calls=0,input_checks=0,generation_submission_start=0;
    dynamic_tail::IoStats generation_start{};
    const char* phase()const{return generation?"generation":"prompt";}
    Matrix* matrix_for(ggml_tensor* t){
        if(!t||t->op!=GGML_OP_MUL_MAT||!t->src[0])return nullptr;
        auto it=matrices.find(t->src[0]->name);return it==matrices.end()?nullptr:&it->second;
    }
    size_t geometry(ggml_tensor* t,const Matrix& mat){
        auto*x=t->src[1];size_t K=mat.f.K,N=mat.f.N;
        if(!x||x->type!=GGML_TYPE_F32||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(x)||!ggml_is_contiguous(t)||x->ne[0]!=int64_t(K)||t->ne[0]!=int64_t(N)||x->ne[1]!=t->ne[1]||x->ne[1]<1||x->ne[1]>128||x->ne[2]!=1||x->ne[3]!=1||t->ne[2]!=1||t->ne[3]!=1)throw std::runtime_error("unsupported projection shape");
        return size_t(x->ne[1]);
    }
    explicit DynamicTailCallback(const std::string& dir,bool on=true):validated(dir),io(7,0,256,[this](uint64_t,int64_t b,int64_t e,size_t){timing.record(phase(),"read",b,e,false,false);}),enabled(on){
        const char*v=std::getenv("DCRCOL_EXEC_BUNDLE");
        if(v){if(!std::strcmp(v,"1"))bundle_size=1;else if(!std::strcmp(v,"2"))bundle_size=2;else if(std::strcmp(v,"4"))throw std::invalid_argument("DCRCOL_EXEC_BUNDLE must be 1,2,4");}
        const char* fp=std::getenv("DCRCOL_FIRST_PREFETCH");
        if(fp){if(!std::strcmp(fp,"0"))first_prefetch=false;else if(std::strcmp(fp,"1"))throw std::invalid_argument("DCRCOL_FIRST_PREFETCH must be 0 or 1");}
        const char* ck=std::getenv("DCRCOL_CHECK_EARLY_INPUT");
        if(ck){if(!std::strcmp(ck,"0"))check_early_input=false;else if(std::strcmp(ck,"1"))throw std::invalid_argument("DCRCOL_CHECK_EARLY_INPUT must be 0 or 1");}
        const char* names[]={"attn_q","attn_k","attn_v","attn_output","ffn_gate","ffn_up","ffn_down"};
        const size_t ns[]={4096,1024,1024,4096,14336,14336,4096},ks[]={4096,4096,4096,4096,4096,4096,14336};
        for(int l=8;l<32;++l)for(int j=0;j<7;++j){auto name="blk."+std::to_string(l)+"."+names[j]+".weight";uint64_t id=(l-8)*7+j;auto f=io.open_tensor(id,dir+"/"+name+".dcrcol");if(f.K!=ks[j]||f.N!=ns[j])throw std::runtime_error("unexpected residual shape: "+name);matrices.emplace(name,Matrix{id,f,(j==3||j==6)?shared_columns::Split::input:shared_columns::Split::output});}
        std::fprintf(stderr,"runtime override: original coefficients fitted with per-input discrete top32; online batch-shared contiguous32 mask differs; no refitting and no quality claim\n");
        std::fprintf(stderr,"continuous runtime bundle=%zu reader=7 max-prefetch-columns=256 first-prefetch=%d early-input-check=%d\n",bundle_size,int(first_prefetch),int(check_early_input));
        if(first_prefetch&&enabled){set_pre=reinterpret_cast<pre_setter>(dlsym(RTLD_DEFAULT,"ggml_backend_sched_set_global_premat"));if(!set_pre)throw std::runtime_error("safe pre-mat hook missing; refusing unsafe ask prefetch");set_pre(&DynamicTailCallback::pre_eval,this);}
    }
    ~DynamicTailCallback(){prefetch.drain();if(set_pre)set_pre(nullptr,nullptr);}
    void start_generation(){generation_start=io.stats();generation_submission_start=runner.submissions();generation=true;runner.phase="generation";io.phase="generation";}
    bool prepare_first(ggml_tensor* t){
        auto*mat=matrix_for(t);if(!mat||failed||pre_ready)throw std::runtime_error("invalid pre-mat preparation state");
        size_t M=geometry(t,*mat),K=mat->f.K,N=mat->f.N;
        auto now=ggml_time_us();timing.record(phase(),"base_execute",base_begin,now);
        activations.resize(M*K);auto b=ggml_time_us();
        ggml_backend_tensor_get(t->src[1],activations.data(),0,activations.size()*4);timing.record(phase(),"readback",b,ggml_time_us());
        b=ggml_time_us();prepared_selection=shared_columns::select(activations.data(),M,K,N,mat->split,32);timing.record(phase(),"selection",b,ggml_time_us(),false);
        size_t C=std::min<size_t>(64*bundle_size,prepared_selection.columns.size());auto id=mat->id;
        std::vector<uint32_t> cols(prepared_selection.columns.begin(),prepared_selection.columns.begin()+C);
        first_future=prefetch.submit([this,id,cols=std::move(cols)]{return io.fetch(id,cols);});
        prepared_tensor=t;pre_ready=true;++pre_calls;if(generation)++generation_pre_calls;
        timing.record(phase(),"pre_base_prepare",now,ggml_time_us(),false,false);base_begin=ggml_time_us();return true;
    }
    static bool pre_eval(ggml_tensor*t,bool ask,void*u)noexcept{
        auto&s=*static_cast<DynamicTailCallback*>(u);if(std::this_thread::get_id()!=s.owner_thread){s.failed=true;return ask;}if(ask)return s.enabled&&s.first_prefetch&&s.matrix_for(t);
        try{return s.prepare_first(t);}catch(const std::exception&e){s.prefetch.drain();s.failed=true;std::fprintf(stderr,"premat prefetch FAIL %s\n",e.what());return false;}
    }
    static bool eval(ggml_tensor*t,bool ask,void*u)noexcept{
        auto&s=*static_cast<DynamicTailCallback*>(u);if(std::this_thread::get_id()!=s.owner_thread){s.failed=true;return ask;}try{return s.apply(t,ask);}catch(const std::exception&e){s.prefetch.drain();s.failed=true;std::fprintf(stderr,"dynamic correction FAIL tensor=%s error=%s\n",t?t->name:"null",e.what());return false;}
    }
    bool apply(ggml_tensor*t,bool ask){
        if(!t)return false;auto*mat=matrix_for(t);bool terminal=!std::strcmp(t->name,"result_output");
        if(ask){if(mat||terminal){base_begin=ggml_time_us();return true;}return false;}
        if(!mat&&!terminal)return true;
        timing.record(phase(),"base_execute",base_begin,ggml_time_us());if(!mat)return true;
        if(failed)throw std::runtime_error("prior correction failed");
        size_t M=geometry(t,*mat),K=mat->f.K,N=mat->f.N;auto*x=t->src[1];
        ++calls;if(generation)++generation_calls;if(!enabled)return true;
        output.resize(M*N);auto&a=activations;auto&y=output;auto b=ggml_time_us();shared_columns::Selection sel;
        if(first_prefetch){
            if(!pre_ready||prepared_tensor!=t||a.size()!=M*K)throw std::runtime_error("missing matching pre-mat input preparation");
            if(check_early_input){input_check.resize(M*K);ggml_backend_tensor_get(x,input_check.data(),0,input_check.size()*4);if(std::memcmp(a.data(),input_check.data(),a.size()*4))throw std::runtime_error("pre-mat input differs after matrix");++input_checks;}
            sel=std::move(prepared_selection);pre_ready=false;prepared_tensor=nullptr;
        }else{a.resize(M*K);ggml_backend_tensor_get(x,a.data(),0,a.size()*4);}
        ggml_backend_tensor_get(t,y.data(),0,y.size()*4);timing.record(phase(),"readback",b,ggml_time_us());
        if(!first_prefetch){b=ggml_time_us();sel=shared_columns::select(a.data(),M,K,N,mat->split,32);timing.record(phase(),"selection",b,ggml_time_us(),false);}
        if(sel.columns.size()!=(mat->split==shared_columns::Split::input?1024:128))throw std::runtime_error("unexpected shared column count");
        selected+=sel.columns.size();if(generation)generation_selected+=sel.columns.size();
        const size_t group_columns=64*bundle_size;
        auto columns=[&](size_t off){size_t C=std::min(group_columns,sel.columns.size()-off);return std::vector<uint32_t>(sel.columns.begin()+off,sel.columns.begin()+off+C);};
        std::future<std::vector<uint8_t>>next;
        for(size_t off=0;off<sel.columns.size();off+=group_columns){
            size_t C=std::min(group_columns,sel.columns.size()-off),count=(C+63)/64;
            auto wb=ggml_time_us();auto blob=off?next.get():(first_prefetch?first_future.get():io.fetch(mat->id,columns(off)));
            timing.record(phase(),off?"later_group_wait":"first_group_wait",wb,ggml_time_us(),false,false);
            if(off+C<sel.columns.size()){auto cols=columns(off+C);auto id=mat->id;next=prefetch.submit([this,id,cols=std::move(cols)]{return io.fetch(id,cols);});}
            b=ggml_time_us();if(blob.size()!=C*mat->f.stride)throw std::runtime_error("group read size mismatch");
            std::vector<uint8_t>*rp[4];const float*xp[4];float*yp[4];
            for(size_t j=0;j<count;++j){
                auto&raw=raw_workspace[j];auto&input=input_workspace[j];auto&d=delta_workspace[j];size_t cols=std::min<size_t>(64,C-j*64);
                raw.resize(64*mat->f.stride);std::memcpy(raw.data(),blob.data()+j*64*mat->f.stride,cols*mat->f.stride);if(cols<64)std::fill(raw.begin()+cols*mat->f.stride,raw.end(),0);
                input.resize(M*64);d.resize(M*N);
                for(size_t r=0;r<M;++r){if(cols<64)std::fill(input.begin()+r*64,input.begin()+(r+1)*64,0.f);for(size_t c=0;c<cols;c+=32)std::memcpy(input.data()+r*64+c,a.data()+r*K+sel.columns[off+j*64+c],std::min<size_t>(32,cols-c)*sizeof(float));}
                rp[j]=&raw;xp[j]=input.data();yp[j]=d.data();
            }
            timing.record(phase(),"cpu_pack",b,ggml_time_us(),false);
            b=ggml_time_us();gemms+=count;if(generation)generation_gemms+=count;runner.run_bundle(rp,xp,int(N),int(M),yp,count);
            auto ab=ggml_time_us();for(size_t j=0;j<count;++j)if(!correction_host::add_finite(y.data(),delta_workspace[j].data(),y.size()))throw std::runtime_error("nonfinite output");
            timing.record(phase(),"cpu_accumulate",ab,ggml_time_us(),false,false);timing.record(phase(),"correction_total",b,ggml_time_us(),false);
        }
        b=ggml_time_us();ggml_backend_tensor_set(t,y.data(),0,y.size()*4);timing.record(phase(),"output_copy",b,ggml_time_us());return true;
    }
    void summary(){
        prefetch.drain();timing.summary();
        std::fprintf(stderr,"dynamic premat calls=%llu generation=%llu input-checks=%llu\n",(unsigned long long)pre_calls,(unsigned long long)generation_pre_calls,(unsigned long long)input_checks);
        std::fprintf(stderr,"dynamic submissions total=%llu generation=%llu configured-bundle=%zu\n",(unsigned long long)runner.submissions(),(unsigned long long)(runner.submissions()-generation_submission_start),bundle_size);
        std::fprintf(stderr,"dynamic gemms total=%llu generation=%llu\n",(unsigned long long)gemms,(unsigned long long)generation_gemms);
        auto s=io.stats();std::fprintf(stderr,"dynamic generation io logical-bytes=%llu direct-bytes=%llu read-requests=%llu\n",(unsigned long long)(s.request_bytes-generation_start.request_bytes),(unsigned long long)(s.physical_requested_bytes-generation_start.physical_requested_bytes),(unsigned long long)(s.read_requests-generation_start.read_requests));
        std::fprintf(stderr,"dynamic correction summary calls=%llu generation-calls=%llu selected-columns=%llu generation-selected-columns=%llu logical-request-bytes=%llu direct-request-bytes=%llu staging-worker-sum-us=%llu cache-copy-sum-us=%llu graph-peak-bytes=%zu failed=%d\n",(unsigned long long)calls,(unsigned long long)generation_calls,(unsigned long long)selected,(unsigned long long)generation_selected,(unsigned long long)s.request_bytes,(unsigned long long)s.physical_requested_bytes,(unsigned long long)s.staging_copy_us,(unsigned long long)s.cache_copy_us,runner.peak_bytes(),int(failed));
    }
};
