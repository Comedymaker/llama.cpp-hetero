#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <sys/stat.h>
#include "evict-queue.h"
#include "split-read.h"
#include "q3g32-read.h"
#include "../format/mix-read.h"
#include "compact-read.h"
#include "gate35-read.h"
#include "gate35-fp16-read.h"
#include "arq2-read.h"
#include "arq2r-read.h"
#include <atomic>
#include <mutex>

namespace {
std::mutex gate35_mask_mutex;
std::mutex gate35_fp16_load_mutex;
uint8_t gate35_masks[24][32] = {};
bool gate35_mask_ready[24] = {};
uint8_t arq2r_projection_masks[24][7][32] = {};
bool arq2r_projection_ready[24] = {};
std::atomic<uint64_t> gate35_token{1};
}
// A null mask explicitly invalidates the layer, preventing reuse next round.
extern "C" LLAMA_API bool llama_gate35_set_mask(int layer, const uint8_t * mask) {
 if(layer<8 || layer>=32) return false;
 std::lock_guard<std::mutex> lock(gate35_mask_mutex);
 gate35_mask_ready[layer-8]=false;
 if(!mask) return true;
 for(unsigned i=0;i<32;++i) if(mask[i]>2) return false;
 std::memcpy(gate35_masks[layer-8],mask,32);
 gate35_mask_ready[layer-8]=true;
 return true;
}
// Capture the complete layer atomically. nullptr restores legacy depth masks.
extern "C" LLAMA_API bool llama_arq2r_set_projection_masks(int layer, const uint8_t *masks) {
 if(layer<8 || layer>=32) return false;
 std::lock_guard<std::mutex> lock(gate35_mask_mutex);
 arq2r_projection_ready[layer-8]=false;
 if(!masks) return true;
 for(unsigned i=0;i<7*32;++i) if(masks[i]>7) return false;
 std::memcpy(arq2r_projection_masks[layer-8],masks,7*32);
 arq2r_projection_ready[layer-8]=true;
 return true;
}
static int arq2r_projection_index(const char *name) {
 int layer=0,used=0;
 if(!name || std::sscanf(name,"blk.%d.%n",&layer,&used)!=1 || !used) return -1;
 const char *names[]={"attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight","ffn_gate.weight","ffn_up.weight","ffn_down.weight"};
 for(int i=0;i<7;++i) if(!std::strcmp(name+used,names[i])) return i;
 return -1;
}
static bool gate35_projection(const char *name,int &layer,bool &split) {
 int used=0; if(std::sscanf(name,"blk.%d.%n",&layer,&used)!=1 || layer<8 || layer>=32 || !used) return false;
 const char *suffix=name+used;
 const char *names[]={"attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight","ffn_gate.weight","ffn_up.weight","ffn_down.weight"};
 for(unsigned i=0;i<7;++i) if(!std::strcmp(suffix,names[i])) {split=i==3||i==6;return true;}
 return false;
}
// Experimental external compact transport. The admission hook must account for
// the allocation and its full lifetime, including in-flight/retired buffers.
// No fallback to unbounded allocation when the hook is missing.
static bool gate35_load_fp16(const ggml_tensor *src,ggml_tensor *dst,int layer,bool split) {
 const uint64_t begin=g35f16::now_us(); uint64_t lock_us=0,admission_us=0,alloc_us=0,register_us=0;
 g35f16::Layout layout{}; g35f16::Stats stats{}; bool result=false;
 const char *tensor=src?src->name:"(null)";
 const auto run=[&]() -> bool {
 std::lock_guard<std::mutex> load_lock(gate35_fp16_load_mutex);
 lock_us=g35f16::now_us()-begin;
 if(!src || !dst || !dst->buffer || !dst->data || !src->name[0]) return false;
 uint8_t mask[32];
 {std::lock_guard<std::mutex> lock(gate35_mask_mutex);if(!gate35_mask_ready[layer-8])return false;std::memcpy(mask,gate35_masks[layer-8],32);}
 const char *dir=std::getenv("LLAMA_GATE35_FP16_DIR"); if(!dir||!*dir)return false;
 std::string name(src->name); const std::string suffix=".weight";
 if(name.size()<suffix.size() || name.compare(name.size()-suffix.size(),suffix.size(),suffix))return false;
 name.resize(name.size()-suffix.size());
 std::string path=std::string(dir)+"/"+name+".residual.g35f16";
 if(!g35f16::plan(src->ne[0],src->ne[1],split,mask,layout))return false;
 using admit_fn=bool(*)(size_t);
 using register_fn=bool(*)(void *,ggml_backend_buffer_t,void *,size_t,uint32_t);
 static void *backend=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_NOLOAD);
 auto admit=backend?(admit_fn)dlsym(backend,"llama_g35f16_budget_admit"):nullptr;
 auto reg=backend?(register_fn)dlsym(backend,"ggml_hexagon_g35f16_register"):nullptr;
 uint64_t tick=g35f16::now_us(); const bool admitted=admit && reg && admit(size_t(layout.total_bytes)); admission_us=g35f16::now_us()-tick;
 if(!admitted) {LLAMA_LOG_ERROR("G35F16 budget admission unavailable or denied\n");return false;}
 // These variable-size payloads must be freed on retirement, not retained by
 // the executable's layer-identity slot pool (whose budget cannot be reclaimed
 // while the next reader is waiting). Resolve the actual base allocator.
 using alloc_fn=ggml_backend_buffer_t(*)(ggml_backend_buffer_type_t,size_t);
 static void *base_handle=dlopen("libggml-base.so",RTLD_NOW|RTLD_NOLOAD);
 static auto allocate=base_handle?(alloc_fn)dlsym(base_handle,"ggml_backend_buft_alloc_buffer"):nullptr;
 if(!allocate)return false;
 tick=g35f16::now_us(); ggml_backend_buffer_t buffer=allocate(ggml_backend_buffer_get_type(dst->buffer),size_t(layout.total_bytes)); alloc_us=g35f16::now_us()-tick;
 if(!buffer)return false;
 bool transferred=false;
 try {
  void *payload=ggml_backend_buffer_get_base(buffer); g35f16::Layout actual{};
  const uint64_t token=gate35_token.fetch_add(1);
  if(payload && token && token<=UINT32_MAX && g35f16::read_selected_copy(path.c_str(),src->ne[0],src->ne[1],split,mask,payload,size_t(layout.total_bytes),actual,&stats)) {
   tick=g35f16::now_us(); transferred=reg(dst->data,buffer,payload,size_t(layout.total_bytes),uint32_t(token)); register_us=g35f16::now_us()-tick;
  }
 } catch(...) {if(!transferred)ggml_backend_buffer_free(buffer);throw;}
 if(!transferred)ggml_backend_buffer_free(buffer);
 return transferred;
 };
 result=run(); const uint64_t end=g35f16::now_us();
 LLAMA_LOG_INFO("G35F16_HOST tensor=%s selected=%llu bytes=%llu chunks=%llu lock_us=%llu admission_us=%llu alloc_us=%llu read_us=%llu validate_us=%llu copy_us=%llu descriptor_us=%llu register_us=%llu total_us=%llu begin_us=%llu end_us=%llu ok=%d\n",tensor,(unsigned long long)layout.selected,(unsigned long long)stats.bytes,(unsigned long long)stats.chunks,(unsigned long long)lock_us,(unsigned long long)admission_us,(unsigned long long)alloc_us,(unsigned long long)stats.pread_us,(unsigned long long)stats.validate_us,(unsigned long long)stats.copy_us,(unsigned long long)stats.descriptor_us,(unsigned long long)register_us,(unsigned long long)(end-begin),(unsigned long long)begin,(unsigned long long)end,int(result));
 return result;
}
static bool gate35_load(const ggml_tensor *src,void *dst,int layer,bool split) {
 uint8_t mask[32];
 {std::lock_guard<std::mutex> lock(gate35_mask_mutex);if(!gate35_mask_ready[layer-8]) {LLAMA_LOG_ERROR("G351 mask missing for layer %d\n",layer);return false;}std::memcpy(mask,gate35_masks[layer-8],32);}
 const char *dir=std::getenv("LLAMA_GATE35_DIR");
 std::string path=std::string(dir)+"/"+src->name+".inc";
 gate35_read::stats stats{};const int64_t begin=ggml_time_us();
 if(!gate35_read::selected(path.c_str(),src->ne[0],src->ne[1],split,mask,dst,ggml_nbytes(src),&stats)) {LLAMA_LOG_ERROR("G351 selected read failed: %s\n",src->name);return false;}
 const uint64_t tiles=uint64_t(src->ne[0]/32)*uint64_t(src->ne[1]/32);
 const size_t actual=size_t((tiles*4+127)&~uint64_t(127))+size_t(tiles*512);
 using reg_fn=void(*)(void*,size_t,uint32_t,uint32_t);
 static void *handle=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_NOLOAD);
 static reg_fn reg=handle?(reg_fn)dlsym(handle,"ggml_hexagon_mixcompact_register_validated_tagged"):nullptr;
 const uint64_t token=gate35_token.fetch_add(1);
 if(!reg || !token || token>UINT32_MAX) return false;
 reg(dst,actual,uint32_t(token),gate35_format::tensor_tag);
 LLAMA_LOG_INFO("G351 tensor=%s selected_read_bytes=%llu header_bytes=%llu copied_bytes=%llu read_us=%llu copy_us=%llu begin_us=%lld end_us=%lld\n",src->name,(unsigned long long)stats.requested_bytes,(unsigned long long)stats.header_bytes,(unsigned long long)stats.copied_bytes,(unsigned long long)stats.read_us,(unsigned long long)stats.copy_us,(long long)begin,(long long)ggml_time_us());
 return true;
}
static bool q4_prepacked_read(const ggml_tensor *src,void *dst,void*ctx,ggml_tensor *target=nullptr){
 if(const char *dir=std::getenv("LLAMA_ARQ2_DIR")) {
  int layer=0; bool split=false;
  if(arq2::projection(src->name,layer,split)) {
   size_t bytes=0;
   using reg_fn=bool(*)(void *,size_t,int,const char *);
   static void *handle=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_NOLOAD);
   static auto reg=handle?(reg_fn)dlsym(handle,"ggml_hexagon_arq2_register"):nullptr;
   if(!arq2::plan(src->ne[0],src->ne[1],split,bytes) || !reg || !reg(dst,bytes,split?1:0,src->name)) {
    LLAMA_LOG_ERROR("ARQ2 required sidecar invalid or registration failed: %s\n",src->name);return false;
   }
   if(const char *residual_dir=std::getenv("LLAMA_ARQ2R_DIR")) {
    if(!target||!target->buffer||!*residual_dir)return false;
    uint8_t mask[32];
    {std::lock_guard<std::mutex> lock(gate35_mask_mutex);
     if(arq2r_projection_ready[layer-8]) { const int p=arq2r_projection_index(src->name); if(p<0)return false; std::memcpy(mask,arq2r_projection_masks[layer-8][p],32); }
     else { if(!gate35_mask_ready[layer-8])return false; for(unsigned i=0;i<32;++i) mask[i]=gate35_masks[layer-8][i]==2?3:gate35_masks[layer-8][i]; }}
    arq2r::layout layout{}; if(!arq2r::plan(src->ne[0],src->ne[1],mask,layout))return false;
    using admit_fn=bool(*)(size_t); using alloc_fn=ggml_backend_buffer_t(*)(ggml_backend_buffer_type_t,size_t);
    using reg24_fn=bool(*)(void*,ggml_backend_buffer_t,void*,size_t,uint32_t,uint32_t);
    static void *base=dlopen("libggml-base.so",RTLD_NOW|RTLD_NOLOAD);
    auto alloc=base?(alloc_fn)dlsym(base,"ggml_backend_buft_alloc_buffer"):nullptr;
    auto admit=handle?(admit_fn)dlsym(handle,"llama_g35f16_budget_admit"):nullptr;
    auto reg24=handle?(reg24_fn)dlsym(handle,"ggml_hexagon_arq2r_register"):nullptr;
    constexpr size_t arq2r_bounce_bytes=768*1024;
    // Serialize admission and the actual RPC allocation so concurrent readers
    // cannot all pass against the same free budget. The small bounce buffers
    // remain bounded by the reader pools and fit within the 32 MiB safety.
    std::unique_lock<std::mutex> allocation_lock(gate35_fp16_load_mutex);
    if(!alloc||!admit||!reg24||layout.total>SIZE_MAX-arq2r_bounce_bytes || !admit(layout.total+arq2r_bounce_bytes)) { LLAMA_LOG_ERROR("ARQ2R allocation admission denied\n");return false; }
    ggml_backend_buffer_t buffer=alloc(ggml_backend_buffer_get_type(target->buffer),layout.total);
    if(!buffer)return false;
    allocation_lock.unlock();
    bool transferred=false; uint64_t read_us=0,copy_us=0,read_bytes=0; arq2r::layout actual{};
    const bool column_head=split || std::strstr(src->name,".attn_output.weight")!=nullptr;
    try {
      void *payload=ggml_backend_buffer_get_base(buffer); const uint64_t token=gate35_token.fetch_add(1);
      if(payload && token && token<=UINT32_MAX &&
         arq2r::read_selected(residual_dir,src->name,src->ne[0],src->ne[1],column_head,mask,payload,layout.total,actual,read_us,copy_us,read_bytes))
         transferred=reg24(dst,buffer,payload,layout.total,uint32_t(token),uint32_t(layout.selected));
    } catch(...) { if(!transferred)ggml_backend_buffer_free(buffer);throw; }
    if(!transferred)ggml_backend_buffer_free(buffer);
    LLAMA_LOG_INFO("ARQ2R_HOST tensor=%s selected_tiles=%zu stage_records=%zu payload_bytes=%llu read_us=%llu copy_us=%llu ok=%d staged_bytes=%zu\n",src->name,layout.selected,layout.records,(unsigned long long)read_bytes,(unsigned long long)read_us,(unsigned long long)copy_us,int(transferred),layout.records*arq2r::tile_bytes);
    if(!transferred)return false;
   }
   return true;
  }
 }
 if(std::getenv("LLAMA_GATE35_FP16_DIR")){int layer;bool split;if(gate35_projection(src->name,layer,split))return gate35_load_fp16(src,target,layer,split);}
 if(std::getenv("LLAMA_GATE35_DIR")){int layer;bool split;if(gate35_projection(src->name,layer,split))return gate35_load(src,dst,layer,split);}
 if(std::getenv("LLAMA_MIX_COMPACT_DIR"))return mixcompact_read(ctx,src,dst);
 if(std::getenv("LLAMA_MIX_G32_DIR")){LLAMA_LOG_ERROR("Q34 runtime rejects legacy noncompact MIX_G32\n");return false;}
 if(std::getenv("LLAMA_Q3_GROUP32_DIR"))return q3g32_read(ctx,src,dst);
 if(std::getenv("LLAMA_Q4_SPLIT_DIR"))return q4_split_read(ctx,src,dst);
 struct header { char magic[8];uint32_t version,type;uint64_t k,n,bytes; } h{};
 const char *dir=std::getenv("LLAMA_Q4_PREPACK_DIR");
 if(!dir || !*dir){LLAMA_LOG_ERROR("Q4 auxiliary tensor requires LLAMA_Q4_PREPACK_DIR: %s\n",src->name);return false;}
 std::string path=std::string(dir)+"/"+src->name+".q4tile";
 int fd=open(path.c_str(),O_RDONLY);if(fd<0)return false;
 struct stat st{};bool valid=fstat(fd,&st)==0&&pread(fd,&h,sizeof h,0)==sizeof h;
 const size_t bytes=ggml_nbytes(src),padded=(bytes+4095)&~size_t(4095);
 valid=valid&&!memcmp(h.magic,"HTPQ4T1\0",8)&&h.version==1&&h.type==GGML_TYPE_Q4_0&&h.k==(uint64_t)src->ne[0]&&h.n==(uint64_t)src->ne[1]&&h.bytes==bytes&&st.st_size==(off_t)(4096+padded);
 if(!valid){close(fd);return false;}
 const int64_t before_begin=ggml_time_us();int before_rc=posix_fadvise(fd,4096,padded,POSIX_FADV_DONTNEED);
 const int64_t begin=ggml_time_us();size_t loaded=0;
 while(loaded<bytes){ssize_t got=pread(fd,(uint8_t*)dst+loaded,bytes-loaded,4096+loaded);if(got<0&&errno==EINTR)continue;if(got<=0){int saved=errno;close(fd);LLAMA_LOG_ERROR("q4 pread HTP failed tensor=%s loaded=%zu errno=%d\n",src->name,loaded,saved);return false;}loaded+=(size_t)got;}
 const int64_t read_end=ggml_time_us();fp16_evictions().submit(fd,4096,padded,src->name);const int64_t end=ggml_time_us();
 LLAMA_LOG_INFO("q4 prepacked tensor=%s bytes=%zu before_us=%lld read_us=%lld enqueue_us=%lld copy_us=0 before_rc=%d before_begin_us=%lld begin_us=%lld read_end_us=%lld end_us=%lld ok=%d route=buffered-pread-to-HTP-async-evict staging=0\n",src->name,bytes,(long long)(begin-before_begin),(long long)(read_end-begin),(long long)(end-read_end),before_rc,(long long)before_begin,(long long)begin,(long long)read_end,(long long)end,before_rc==0);
 return before_rc==0;
}
