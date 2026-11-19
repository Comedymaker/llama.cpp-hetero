#include "llama.h"
#include "llama-ext.h"
#include "ggml-backend.h"
#include "verified-private-api.h"
#include "dynamic-callback.h"
#include "bundle-unit.h"
// The bundle probe includes count-one comparisons and all bundle widths.
static bool correction_runner_unit(){return correction_bundle_unit();}
static std::unique_ptr<DynamicTailCallback> dynamic_callback;
static bool dynamic_generation_phase=false;
#include <algorithm>
#include <map>
#include "slot-pool.h"
#include <dlfcn.h>
#include <vector>
#include <mutex>
#include <cmath>
#include <cstring>
#include "gate_runtime.h"
#include "shard_projection_gate.h"
// Expensive diagnostic only: the scheduler synchronizes at each selected F32
// node so the first non-finite graph result can be located. Never enable for
// a performance measurement.
static bool arq2_trace_eval(struct ggml_tensor *t, bool ask, void *) {
    if (ask) return t && t->type == GGML_TYPE_F32;
    if (!t || !t->data || t->type != GGML_TYPE_F32) return true;
    const size_t bytes = ggml_nbytes(t);
    if (bytes > size_t(128) * 1024 * 1024) { std::fprintf(stderr,"ARQ2_TRACE_SKIP name=%s bytes=%zu\n",t->name,bytes); return true; }
    std::vector<uint8_t> raw(bytes);
    ggml_backend_tensor_get(t,raw.data(),0,bytes);
    double maximum=0; size_t bad=0, total=0; uint64_t first=0;
    for (int64_t i3=0;i3<t->ne[3];++i3) for (int64_t i2=0;i2<t->ne[2];++i2)
    for (int64_t i1=0;i1<t->ne[1];++i1) for (int64_t i0=0;i0<t->ne[0];++i0) {
        size_t off=size_t(i0)*t->nb[0]+size_t(i1)*t->nb[1]+size_t(i2)*t->nb[2]+size_t(i3)*t->nb[3];
        if (off>bytes || bytes-off<sizeof(float)) { std::fprintf(stderr,"ARQ2_TRACE_BAD_STRIDE name=%s\n",t->name); return false; }
        float value; std::memcpy(&value,raw.data()+off,sizeof(value));
        if (!std::isfinite(value)) { if (!bad) first=total; ++bad; } else maximum=std::max(maximum,double(std::abs(value)));
        ++total;
    }
    std::fprintf(stderr,"ARQ2_TRACE name=%s op=%s shape=%lld,%lld,%lld,%lld strides=%zu,%zu,%zu,%zu max=%g bad=%zu first=%llu\n",
        t->name,ggml_op_name(t->op),(long long)t->ne[0],(long long)t->ne[1],(long long)t->ne[2],(long long)t->ne[3],
        t->nb[0],t->nb[1],t->nb[2],t->nb[3],maximum,bad,(unsigned long long)first);
    return true;
}

static FILE *fixed_tree=nullptr;
static bool fixed_replay=false;
static bool fixed_open() {
    const char *r=std::getenv("ZX_FIXED_REPLAY"), *w=std::getenv("ZX_FIXED_RECORD");
    if (!r && !w) return true;
    if ((r && w) || std::getenv("G35_RECORD") || std::getenv("G35_REPLAY")) return false;
    fixed_replay=r!=nullptr;
    fixed_tree=std::fopen(r?r:w,r?"r":"w");
    return fixed_tree!=nullptr;
}

static FILE *mask_file=nullptr;
static bool mask_replay=false;
static bool mask_open() {
    const char *r=std::getenv("ZX_MASK_REPLAY"), *w=std::getenv("ZX_MASK_RECORD");
    if (!r && !w) return true;
    if ((r && w) || !std::getenv("LLAMA_ARQ2R_PROJECTION_GATES") ||
        std::strcmp(std::getenv("LLAMA_ARQ2R_PROJECTION_GATES"),"1")) return false;
    mask_replay=r!=nullptr; mask_file=std::fopen(r?r:w,r?"rb":"wb");
    if (!mask_file) return false;
    const char magic[8]={'Z','X','M','A','S','K','1','\n'}; char read_magic[8];
    return mask_replay ? std::fread(read_magic,1,8,mask_file)==8 && !std::memcmp(magic,read_magic,8)
                       : std::fwrite(magic,1,8,mask_file)==8;
}
static bool mask_apply(int layer,size_t n,const char *phase,uint64_t call,uint8_t *masks) {
    if (!mask_file) return true;
    // Explicit fixed-width little-endian metadata, followed by all 224 mask bytes.
    uint8_t header[24]={}; header[0]='M'; header[1]=!std::strcmp(phase,"generation")?1:0;
    auto put=[&](int off,uint64_t x,int bytes){for(int i=0;i<bytes;++i)header[off+i]=uint8_t(x>>(8*i));};
    put(4,uint32_t(layer),4); put(8,n,8); put(16,call,8);
    for(int i=0;i<224;++i) if(masks[i]>7) return false;
    if (!mask_replay) return std::fwrite(header,1,24,mask_file)==24 && std::fwrite(masks,1,224,mask_file)==224;
    uint8_t h[24], recorded[224];
    if(std::fread(h,1,24,mask_file)!=24 || std::memcmp(h,header,24) ||
       std::fread(recorded,1,224,mask_file)!=224) return false;
    int disagreements=0; for(int i=0;i<224;++i) disagreements+=recorded[i]!=masks[i];
    if(disagreements) {std::fprintf(stderr,"ZXMASK mismatch phase=%s call=%llu layer=%d rows=%zu bytes=%d\n",phase,(unsigned long long)call,layer,n,disagreements);return false;}
    std::memcpy(masks,recorded,224); return true;
}
static bool mask_close() {
    if (!mask_file) return true;
    bool ok=mask_replay ? std::fgetc(mask_file)==EOF && !std::ferror(mask_file) : std::fflush(mask_file)==0;
    if(std::fclose(mask_file))ok=false; mask_file=nullptr;
    if(ok)std::fprintf(stderr,"ZXMASK complete\n"); return ok;
}
static FILE * diag_file=nullptr;
static bool diag_replay=false;
static uint64_t g35_timing_call=0;
static const char *g35_timing_phase="prompt";
static bool g35_timing_enabled(){const char *p=std::getenv("G35_TIMING");return p&&!std::strcmp(p,"1");}
static void g35_timing_event(const char *phase,uint64_t call,int layer,const char *kind,int64_t start,int64_t end){if(g35_timing_enabled())std::fprintf(stderr,"G35TIME phase=%s call=%llu layer=%d kind=%s start_us=%lld end_us=%lld\n",phase,(unsigned long long)call,layer,kind,(long long)start,(long long)end);}
static bool diag_open(){const char *r=std::getenv("G35_REPLAY"),*w=std::getenv("G35_RECORD");if(r&&w)return false;if(r||w){diag_replay=r;diag_file=std::fopen(r?r:w,r?"r":"w");if(!diag_file)return false;}return true;}
static uint64_t diag_hash(const void *p,size_t n){uint64_t h=14695981039346656037ULL;const auto *b=(const unsigned char*)p;for(size_t i=0;i<n;++i){h^=b[i];h*=1099511628211ULL;}return h;}
static void diag_rows(const char *kind,int layer,const float *p,int rows,int cols){static unsigned call=0;if(!diag_file||!p)return;unsigned id=call++;for(int i=0;i<rows;++i)std::fprintf(stderr,"G35DIAG call=%u %s layer=%d row=%d cols=%d hash=%016llx\n",id,kind,layer,i,cols,(unsigned long long)diag_hash(p+size_t(i)*cols,size_t(cols)*sizeof(float)));const char *dir=std::getenv("G35_DUMP_DIR");if(dir&&*dir){char path[1024];std::snprintf(path,sizeof(path),"%s/%08u-%s-L%d.bin",dir,id,kind,layer);FILE *f=std::fopen(path,"wb");if(!f||std::fwrite(p,sizeof(float),size_t(rows)*cols,f)!=size_t(rows)*cols||std::fclose(f)){std::fprintf(stderr,"G35DIAG dump failed: %s\n",path);std::abort();}}}
static bool gate35_enabled() { const char *p=std::getenv("LLAMA_GATE35_DIR"),*q=std::getenv("LLAMA_ARQ2R_DIR"); return (p && *p)||(q&&*q); }
static bool gate35_async_gate() { const char *q=std::getenv("LLAMA_ARQ2R_DIR"),*s=std::getenv("LLAMA_ARQ2R_SCHEDULE"); if(q&&*q)return s&&!std::strcmp(s,"prefetch"); const char *p=std::getenv("G35_ASYNC_GATE"); return p && !std::strcmp(p,"1"); }
static bool gate35_prefetch() { const char *q=std::getenv("LLAMA_ARQ2R_DIR");const char *p=std::getenv(q&&*q?"LLAMA_ARQ2R_SCHEDULE":"LLAMA_GATE35_SCHEDULE"); return gate35_async_gate() || (p && !std::strcmp(p,"prefetch")); }
static void *gate35_library=nullptr;
static gate35_runtime *gate35_handle=nullptr;
using gate35_create_fn=int(*)(const char *,gate35_runtime **);
using gate35_destroy_fn=int(*)(gate35_runtime *);
using gate35_predict_fn=int(*)(gate35_runtime *,unsigned,const float *,size_t,uint8_t *,uint8_t *);
using gate35_mask_fn=bool(*)(int,const uint8_t *);
static gate35_predict_fn gate35_predict=nullptr;
static gate35_destroy_fn gate35_destroy_runtime=nullptr;
static gate35_mask_fn gate35_set_mask=nullptr;
static projection_gate::Runtime projection_runtime;
static gate35_mask_fn projection_set_masks=nullptr;
static bool projection_enabled(){const char *p=std::getenv("LLAMA_ARQ2R_PROJECTION_GATES");return p&&!std::strcmp(p,"1");}
static bool gate35_init() {
 if(!diag_open()){std::fprintf(stderr,"G35DIAG trace open failed\n");return false;}
 if(projection_enabled()) {
  if(diag_file){std::fprintf(stderr,"projection gates do not support G35_RECORD/G35_REPLAY\n");return false;}
  const char *dir=std::getenv("LLAMA_ARQ2R_GATE_DIR");
  projection_set_masks=(gate35_mask_fn)dlsym(RTLD_DEFAULT,"llama_arq2r_set_projection_masks");
  if(!dir||!*dir||!projection_set_masks){std::fprintf(stderr,"projection gate directory or host API unavailable\n");return false;}
  // queue.cpp calls the existing setter with nullptr to clear every layer
  // at the start of decode. In projection mode that reset must clear our ABI.
  gate35_set_mask=projection_set_masks;
  return projection_runtime.load(dir);
 }
 const char *dir=std::getenv(std::getenv("LLAMA_ARQ2R_DIR")?"LLAMA_ARQ2R_GATE_DIR":"LLAMA_GATE35_MODEL_DIR");
 if(!dir||!*dir){std::fprintf(stderr,"LLAMA_GATE35_MODEL_DIR is required\n");return false;}
 gate35_library=dlopen("libgate35.so",RTLD_NOW|RTLD_LOCAL);
 if(!gate35_library){std::fprintf(stderr,"cannot load libgate35.so: %s\n",dlerror());return false;}
 auto create=(gate35_create_fn)dlsym(gate35_library,"gate35_create");
 gate35_predict=(gate35_predict_fn)dlsym(gate35_library,"gate35_predict_batch");
 gate35_destroy_runtime=(gate35_destroy_fn)dlsym(gate35_library,"gate35_destroy");
 gate35_set_mask=(gate35_mask_fn)dlsym(RTLD_DEFAULT,"llama_gate35_set_mask");
 if(!create||!gate35_predict||!gate35_destroy_runtime||!gate35_set_mask||create(dir,&gate35_handle)!=0){std::fprintf(stderr,"G35 runtime or host API unavailable\n");return false;}
 return true;
}
static bool gate35_prepare(int layer,const float *rows,size_t n,const char *timing_phase,uint64_t timing_call) {
 if(projection_enabled()) {
  if(!projection_set_masks||!projection_set_masks(layer,nullptr)||!rows||n<1||n>64)return false;
  uint8_t masks[7*32];const int64_t begin=ggml_time_us();
  const char *d=std::getenv("G35_PROJECTION_DIAG");
  if(!projection_runtime.predict(layer,rows,n,masks,d&&!std::strcmp(d,"1"),!std::strcmp(timing_phase,"generation")))return false;
  const int64_t end=ggml_time_us();g35_timing_event(timing_phase,timing_call,layer,"gate_predict",begin,end);
  if(!mask_apply(layer,n,timing_phase,timing_call,masks)) return false;
  return projection_set_masks(layer,masks);
 }
 if(!gate35_set_mask(layer,nullptr)||!rows||n<1||n>64)return false;
 const char *full=std::getenv("G35_ALL_SINGLE");
 if(!std::getenv("LLAMA_ARQ2R_DIR") && full&&!std::strcmp(full,"1")) {
  uint8_t mask[32];std::fill(mask,mask+32,uint8_t(1));
  std::fprintf(stderr,"G35SINGLE phase=%s layer=%d rows=%zu states=0/32/0\n",timing_phase,layer,n);
  return gate35_set_mask(layer,mask);
 }
 std::vector<uint8_t> token(n*32); uint8_t shared[32];
 const int64_t begin=ggml_time_us();
 if(gate35_predict(gate35_handle,layer,rows,n,token.data(),shared)!=0)return false;
 const int64_t predict_end=ggml_time_us();
 g35_timing_event(timing_phase,timing_call,layer,"gate_predict",begin,predict_end);
 if(diag_file){diag_rows("gate_input",layer,rows,(int)n,4096);std::fprintf(stderr,"G35DIAG gate layer=%d rows=%zu token_hash=%016llx natural_hash=%016llx\n",layer,n,(unsigned long long)diag_hash(token.data(),token.size()),(unsigned long long)diag_hash(shared,32));if(diag_replay){char tag;int l;size_t nr;if(std::fscanf(diag_file," %c %d %zu",&tag,&l,&nr)!=3||tag!='G'||l!=layer||nr!=n)return false;for(int i=0;i<32;++i){unsigned v;if(std::fscanf(diag_file," %u",&v)!=1||v>2)return false;shared[i]=(uint8_t)v;}}else{std::fprintf(diag_file,"G %d %zu",layer,n);for(auto v:shared)std::fprintf(diag_file," %u",unsigned(v));std::fprintf(diag_file,"\n");}std::fprintf(stderr,"G35DIAG gate_applied layer=%d hash=%016llx\n",layer,(unsigned long long)diag_hash(shared,32));}
 if(!gate35_set_mask(layer,shared))return false;
 unsigned counts[3]={}; for (uint8_t state : shared) { if(state>2)return false; ++counts[state]; }
 std::fprintf(stderr,"G35 gate layer=%d feature_layer=%d rows=%zu states=%u/%u/%u gate_us=%lld schedule=%s\n",layer,layer-1,n,counts[0],counts[1],counts[2],(long long)(ggml_time_us()-begin),gate35_prefetch()?"prefetch":"serial");
 return true;
}
using split_begin_fn = int (*)(int);
using split_end_fn = int (*)(int,int);
static bool split_enabled() { const char *v=std::getenv("STAGED_SPLIT"); return v && !std::strcmp(v,"1"); }
static int split_begin(int layer) { auto f=(split_begin_fn)dlsym(RTLD_DEFAULT,"staged_begin_layer"); return f?f(layer):-1; }
static int split_end(int layer,int ok) { auto f=(split_end_fn)dlsym(RTLD_DEFAULT,"staged_end_layer"); return f?f(layer,ok):-1; }
static int split_finish(int layer,int copy) { auto f=(split_end_fn)dlsym(RTLD_DEFAULT,"staged_finish_layer"); return f?f(layer,copy):-1; }
static std::map<llama_context*,int> slots;
static unsigned next_slot=0;
static std::mutex slots_mutex;
static int context_slot(llama_context *ctx){std::lock_guard<std::mutex> lock(slots_mutex);auto it=slots.find(ctx);return it==slots.end()?-1:it->second;}
static bool prepare_layer(llama_context *ctx){int slot;{std::lock_guard<std::mutex> lock(slots_mutex);slot=next_slot++%2;slots[ctx]=slot;}slot_pool::scope scope(slot);return llama_prepare_layer_weights_direct(ctx);}
static int64_t gate35_read_layer(llama_context *ctx){slot_pool::scope scope(context_slot(ctx));return llama_read_layer_weights_direct(ctx);}
static bool gate35_commit_layer(llama_context *ctx){slot_pool::scope scope(context_slot(ctx));return llama_commit_layer_weights_direct(ctx);}
static int decode_layer(llama_context *ctx,llama_batch batch){
 slot_pool::scope scope(context_slot(ctx));const uint64_t before=dynamic_callback?dynamic_callback->calls:0;const uint64_t before_gemms=dynamic_callback?dynamic_callback->gemms:0;const uint64_t before_selected=dynamic_callback?dynamic_callback->selected:0;const uint64_t before_bytes=dynamic_callback?dynamic_callback->io.stats().request_bytes:0;const int64_t begin=ggml_time_us();const int rc=llama_decode(ctx,batch);const int64_t end=ggml_time_us();
 if(batch.embd){timing.record(dynamic_generation_phase?"generation":"prompt","tail_wall",begin,end,false,false);if(dynamic_callback&&dynamic_generation_phase&&rc==0&&dynamic_callback->enabled){const uint64_t g=dynamic_callback->gemms-before_gemms,c=dynamic_callback->selected-before_selected,b=dynamic_callback->io.stats().request_bytes-before_bytes;if(g!=1008||c!=64512||b!=173408256){std::fprintf(stderr,"dynamic round coverage FAIL gemms=%llu columns=%llu logical-bytes=%llu\n",(unsigned long long)g,(unsigned long long)c,(unsigned long long)b);return -4;}}if(dynamic_callback&&dynamic_generation_phase&&rc==0&&dynamic_callback->calls-before!=168){std::fprintf(stderr,"dynamic projection coverage FAIL expected=168 got=%llu\n",(unsigned long long)(dynamic_callback->calls-before));return -3;}}
 return dynamic_callback&&dynamic_callback->failed?-2:rc;
}
#define llama_prepare_layer_weights_direct prepare_layer
#define llama_decode decode_layer
#define main original_layerskip_main
#include "queue.cpp"
#undef main
int main(int argc,char **argv){if(argc==2&&!std::strcmp(argv[1],"--correction-bundle-unit"))return correction_bundle_unit()?0:1;if(argc==2&&!std::strcmp(argv[1],"--correction-runner-unit"))return correction_runner_unit()?0:1;if(argc==2&&!std::strcmp(argv[1],"--correction-selection-unit")){if(!correction_selection_test::unit())return 1;std::fprintf(stderr,"PASS aligned-block batch-shared selection, ties and geometry\n");return 0;}if(argc==2&&!std::strcmp(argv[1],"--correction-host-unit"))return correction_host::unit()?0:1;if(argc==2&&!std::strcmp(argv[1],"--batch-unit")){if(!batch_gain_unit_tests())return 1;if(planned_initial().enabled){gain_tree_cost c{{},1000.,.1,1.};if(c.estimate(12,3)!=planned_initial().verification(12))return 1;c.observe(12,3,900.);c.observe(12,3,800.);if(std::abs(c.estimate(12,3)-880.)>1e-6)return 1;double expected=880.+planned_initial().verification(13)-planned_initial().verification(12);if(std::abs(c.estimate(13,3)-expected)>1e-6)return 1;}return 0;}if(!fixed_open()||!mask_open()||(mask_file&&!gate35_enabled())||(gate35_enabled()&&!gate35_init()))return 2;int rc=original_layerskip_main(argc,argv);if(gate35_handle)gate35_destroy_runtime(gate35_handle);if(gate35_library)dlclose(gate35_library);if(!mask_close())rc=2;if(fixed_tree&&std::fclose(fixed_tree))rc=2;if(dynamic_callback)dynamic_callback->summary();dynamic_callback.reset();return rc;}
