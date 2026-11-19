#pragma once
#include "compact-format.h"
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

// Cache only successful validations, keyed by canonical pathname and guarded by
// the opened file's identity. The files must remain immutable while in use.
struct mixcompact_identity {
    dev_t dev; ino_t ino; off_t size;
    timespec mtime, ctime;
    htp_mix_compact::file_header header;
    uint32_t token;
};
static bool mixcompact_same_stat(const struct stat &a,const struct stat &b) {
    return a.st_dev==b.st_dev && a.st_ino==b.st_ino && a.st_size==b.st_size &&
        a.st_mtim.tv_sec==b.st_mtim.tv_sec && a.st_mtim.tv_nsec==b.st_mtim.tv_nsec &&
        a.st_ctim.tv_sec==b.st_ctim.tv_sec && a.st_ctim.tv_nsec==b.st_ctim.tv_nsec;
}
static bool mixcompact_same_identity(const mixcompact_identity &a,const struct stat &s,
                                     const htp_mix_compact::file_header &h) {
    return a.dev==s.st_dev && a.ino==s.st_ino && a.size==s.st_size &&
        a.mtime.tv_sec==s.st_mtim.tv_sec && a.mtime.tv_nsec==s.st_mtim.tv_nsec &&
        a.ctime.tv_sec==s.st_ctim.tv_sec && a.ctime.tv_nsec==s.st_ctim.tv_nsec &&
        std::memcmp(&a.header,&h,sizeof h)==0;
}
static std::mutex mixcompact_validation_mutex;
static std::unordered_map<std::string,mixcompact_identity> mixcompact_validated;
// Zero is reserved for unvalidated registrations. Never recycle a token.
static uint64_t mixcompact_next_token=1;
// Included after mix-read.h: reuse exact-pread and post-compute eviction ownership.
static bool mixcompact_read(void *ctx,const ggml_tensor *src,void *dst) {
    const char *dir=std::getenv("LLAMA_MIX_COMPACT_DIR");if(!dir)return false;
    const std::string path=std::string(dir)+"/"+src->name+".mixcompact";
    int fd=open(path.c_str(),O_RDONLY);if(fd<0)return false;
    char *resolved=realpath(path.c_str(),nullptr);
    if(!resolved){close(fd);return false;}
    const std::string canonical(resolved);std::free(resolved);
    htp_mix_compact::file_header h{};struct stat st{},after{};
    bool ok=fstat(fd,&st)==0&&mixg32_pread_exact(fd,&h,sizeof h,0)&&
        htp_mix_compact::valid_header(h,src->ne[0],src->ne[1],st.st_size);
    const int64_t before=ggml_time_us();
    const int before_rc=ok?posix_fadvise(fd,0,st.st_size,POSIX_FADV_DONTNEED):-1;
    const int64_t begin=ggml_time_us();
    if(ok)ok=mixg32_pread_exact(fd,dst,(size_t)h.data_bytes,htp_mix_compact::kHeaderBytes);
    const int64_t read_end=ggml_time_us();
    const char *validated="failed";
    int64_t validate_us=0;
    uint32_t validation_token=0;
    if(ok) {
        // Serialize the cache decision and first scan so concurrent reads cannot
        // publish an unvalidated identity or redundantly perform first scans.
        std::lock_guard<std::mutex> lock(mixcompact_validation_mutex);
        const int64_t validation_begin=ggml_time_us();
        ok=fstat(fd,&after)==0 && mixcompact_same_stat(st,after);
        auto it=mixcompact_validated.find(canonical);
        const bool reuse=ok && it!=mixcompact_validated.end() && mixcompact_same_identity(it->second,st,h);
        const char *stage_check=std::getenv("STAGED_SPLIT");
        if(stage_check && *stage_check) {
            using pending_fn=const void *(*)(void*,size_t);
            auto pending=(pending_fn)dlsym(RTLD_DEFAULT,"staged_pending_source");
            if(std::strcmp(stage_check,"1") || !pending || !pending(dst,(size_t)h.data_bytes)) ok=false;
        }
        // Resident sidecars are immutable: do not silently trust a replacement.
        if(ok && it!=mixcompact_validated.end() && !reuse) ok=false;
        if(ok && !reuse) {
            const void *validation_data=dst;
            const char *staged=std::getenv("STAGED_SPLIT");
            if(staged && std::strcmp(staged,"1")==0) {
                using pending_fn=const void *(*)(void*,size_t);
                auto pending=(pending_fn)dlsym(RTLD_DEFAULT,"staged_pending_source");
                validation_data=pending?pending(dst,(size_t)h.data_bytes):nullptr;
            } else if(staged && *staged) validation_data=nullptr;
            ok=validation_data && htp_mix_compact::validate_data(h,validation_data);
        }
        if(ok) ok=fstat(fd,&after)==0 && mixcompact_same_stat(st,after);
        if(ok) {
            validated=reuse?"reused":"first";
            if(reuse) validation_token=it->second.token;
            else if(mixcompact_next_token>UINT32_MAX) ok=false;
            else {
                validation_token=(uint32_t)mixcompact_next_token++;
                mixcompact_validated[canonical]={st.st_dev,st.st_ino,st.st_size,st.st_mtim,st.st_ctim,h,validation_token};
            }
        }
        validate_us=ggml_time_us()-validation_begin;
    }
    using register_fn=void(*)(void*,size_t,uint32_t);
    using register_base_fn=void(*)(void*,size_t,uint32_t,uint32_t);
    static void *handle=dlopen("libggml-hexagon.so",RTLD_NOW|RTLD_NOLOAD);
    static register_fn reg=handle?(register_fn)dlsym(handle,"ggml_hexagon_mixcompact_register_validated"):nullptr;
    static register_base_fn reg_base=handle?(register_base_fn)dlsym(handle,"ggml_hexagon_mixcompact_register_validated_tagged"):nullptr;
    const bool base_only=htp_mix_compact::is_base_only(h);
    if(!ok || (base_only ? !reg_base : !reg)){close(fd);LLAMA_LOG_ERROR("mixcompact invalid load/registration tensor=%s\n",src->name);return false;}
    if(base_only) reg_base(dst,(size_t)h.data_bytes,validation_token,htp_mix_compact::kBaseOnlyTensorTag);
    else reg(dst,(size_t)h.data_bytes,validation_token);
    {std::lock_guard<std::mutex> l(mixg32_mutex);mixg32_jobs[ctx].push_back({fd,0,(size_t)st.st_size,src->name});}
    LLAMA_LOG_INFO("mixcompact read tensor=%s tiles=%llu logical_payload=%llu descriptors=%llu shared_bytes=%llu old_carrier_bytes=%llu before_us=%lld read_us=%lld validated=%s validation_token=%u validate_us=%lld before_rc=%d begin_us=%lld read_end_us=%lld end_us=%lld staging=0 payload_copy_bytes=0 offchip_padding=0\n",
      src->name,(unsigned long long)h.tiles,(unsigned long long)h.payload_bytes,(unsigned long long)h.descriptor_bytes,
      (unsigned long long)h.data_bytes,(unsigned long long)h.tiles*576,(long long)(begin-before),
      (long long)(read_end-begin),validated,validation_token,(long long)validate_us,before_rc,(long long)begin,(long long)read_end,(long long)ggml_time_us());
    return true;
}
