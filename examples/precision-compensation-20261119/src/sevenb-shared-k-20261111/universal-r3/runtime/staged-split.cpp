// Experimental layer-scoped O_DIRECT staging interposer. See README.md.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <cstdint>
#include "format/compact-format.h"

using pread_fn = ssize_t (*)(int, void *, size_t, off_t);
static pread_fn real_pread() { static auto f = (pread_fn)dlsym(RTLD_NEXT,"pread"); if (!f) _exit(120); return f; }
static int64_t tick() { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct header { char magic[8]; uint32_t version,type; uint64_t k,n,bytes; };
struct item { void *src, *dst; size_t size; std::string name; bool ready=false, copied=false; };
struct layer { std::vector<item> items; size_t bytes=0; int slot=-1; bool ready=false, failed=false, finishing=false, read_copy=false; };
static std::mutex mu;
static std::map<int,layer> layers;
static std::atomic<int> active{-1};
static constexpr size_t arena_bytes=112ULL*1024*1024, chunk=8ULL*1024*1024;
struct arena { void *base=nullptr; bool busy=false; size_t uses=0; };
static arena pool[2];
static bool pool_initialized=false, pool_failed=false;
static size_t pool_allocations=0, acquisitions=0, releases=0;
// Arenas intentionally remain allocated until process reclamation: exit-time
// hooks may still be active and must never see a freed staging address.
static void pool_summary() {
 std::lock_guard<std::mutex> lock(mu);
 fprintf(stderr,"POOL_SUMMARY allocations=%zu layer_allocations=0 hot_frees=0 acquisitions=%zu releases=%zu\n",pool_allocations,acquisitions,releases);
}
static bool init_pool() { // mu held
 if(pool_initialized) return !pool_failed;
 pool_initialized=true;
 for(int i=0;i<2;i++) {
   int64_t b=tick(); int rc=posix_memalign(&pool[i].base,4096,arena_bytes); int64_t e=tick();
   if(rc) { pool_failed=true; fprintf(stderr,"POOL_ALLOC slot=%d base=%p bytes=%zu begin_us=%lld end_us=%lld ok=0\n",i,pool[i].base,arena_bytes,(long long)b,(long long)e); break; }
   ++pool_allocations;
   fprintf(stderr,"POOL_ALLOC slot=%d base=%p bytes=%zu begin_us=%lld end_us=%lld ok=1\n",i,pool[i].base,arena_bytes,(long long)b,(long long)e);
 }
 std::atexit(pool_summary);
 return !pool_failed;
}

extern "C" __attribute__((visibility("default"))) int staged_begin_layer(int il) {
 std::lock_guard<std::mutex> lock(mu);
 if(il<0 || active.load()!=-1 || layers.count(il) || layers.size()>=2) return -1;
 if(!init_pool()) return -1;
 int slot=pool[0].busy ? (pool[1].busy ? -1 : 1) : 0;
 if(slot<0) return -1;
 int64_t b=tick(); pool[slot].busy=true; ++pool[slot].uses; ++acquisitions;
 layer l; l.slot=slot; const char *mode=getenv("STAGED_COPY_ON_READ"); l.read_copy=mode && !strcmp(mode,"1"); layers.emplace(il,std::move(l)); active.store(il); int64_t e=tick();
 fprintf(stderr,"POOL_ACQUIRE layer=%d slot=%d base=%p bytes=%zu uses=%zu begin_us=%lld end_us=%lld\n",il,slot,pool[slot].base,arena_bytes,pool[slot].uses,(long long)b,(long long)e);
 return 0;
}
extern "C" __attribute__((visibility("default"))) int staged_end_layer(int il, int ok) {
 std::lock_guard<std::mutex> lock(mu);
 auto it=layers.find(il); if(active.load()!=il || it==layers.end()) return -1;
 active.store(-1); it->second.failed |= !ok; it->second.ready=true;
 return it->second.failed ? -1 : 0;
}
// Caller must have joined the read operation. A zero copy flag discards only.
extern "C" __attribute__((visibility("default"))) int staged_finish_layer(int il, int copy) {
 std::vector<item> items; bool failed=false;
 { std::lock_guard<std::mutex> lock(mu); auto it=layers.find(il);
   if(it==layers.end() || !it->second.ready || it->second.finishing || active.load()==il) return -1;
   it->second.finishing=true; failed=it->second.failed; items.swap(it->second.items); }
 if(copy && !failed) for(auto &x:items) if(!x.copied) {
   int64_t b=tick(); memcpy(x.dst,x.src,x.size); int64_t e=tick();
   fprintf(stderr,"SPLIT_INTERVAL phase=copy layer=%d tensor=%s begin_us=%lld end_us=%lld bytes=%zu ok=1\n",il,x.name.c_str(),(long long)b,(long long)e,x.size);
 }
 { std::lock_guard<std::mutex> lock(mu); auto it=layers.find(il); if(it==layers.end()) return -1;
   int slot=it->second.slot; int64_t b=tick(); pool[slot].busy=false; ++releases; int64_t e=tick();
   fprintf(stderr,"POOL_RELEASE layer=%d slot=%d base=%p bytes=%zu used_bytes=%zu uses=%zu begin_us=%lld end_us=%lld\n",il,slot,pool[slot].base,arena_bytes,it->second.bytes,pool[slot].uses,(long long)b,(long long)e);
   layers.erase(it); }
 return failed ? -1 : 0;
}
// Called by the reader after its full tensor read. The caller must join all
// readers before end/finish, as required by the original layer lifecycle.
static bool complete_tensor(int il, void *buf, void *dst, size_t n) {
 bool read_copy=false; std::string name;
 { std::lock_guard<std::mutex> lock(mu); auto it=layers.find(il);
   if(it==layers.end() || active.load()!=il) return false;
   bool found=false; for(const auto &x:it->second.items) if(x.src==buf && x.dst==dst && x.size==n && !x.ready) {name=x.name; found=true; break;}
   if(!found) return false; read_copy=it->second.read_copy; }
 if(read_copy) {
   int64_t b=tick(); memcpy(dst,buf,n); int64_t e=tick();
   fprintf(stderr,"SPLIT_INTERVAL phase=copy layer=%d tensor=%s begin_us=%lld end_us=%lld bytes=%zu ok=1 location=reader\n",il,name.c_str(),(long long)b,(long long)e,n);
 }
 { std::lock_guard<std::mutex> lock(mu); auto it=layers.find(il);
   if(it==layers.end() || active.load()!=il) return false;
   for(auto &x:it->second.items) if(x.src==buf && x.dst==dst && x.size==n && !x.ready) {x.copied=read_copy; x.ready=true; return true;}
 }
 return false;
}
static ssize_t transfer(int fd,void *dst,size_t n,off_t off) {
 int il=active.load(); if(il<0 || off!=4096 || n<4096) return real_pread()(fd,dst,n,off);
 char proc[64],path[4096]; snprintf(proc,sizeof(proc),"/proc/self/fd/%d",fd);
 ssize_t len=readlink(proc,path,sizeof(path)-1); if(len<0) return real_pread()(fd,dst,n,off); path[len]=0;
 const char *qdir=getenv("LLAMA_Q4_PREPACK_DIR"), *mdir=getenv("LLAMA_MIX_COMPACT_DIR");
 std::string p(path); auto within=[&](const char *base){ if(!base)return false; size_t bl=strlen(base);return p.size()>bl && !p.compare(0,bl,base) && p[bl]=='/'; };
 bool compact=within(mdir); if(!compact&&!within(qdir))return real_pread()(fd,dst,n,off);
 std::string name=p.substr(p.find_last_of('/')+1); int parsed=-1,used=0;
 const char *suffix=compact?".mixcompact":".q4tile"; size_t sl=strlen(suffix);
 if(sscanf(name.c_str(),"blk.%d.%n",&parsed,&used)!=1 || !used || parsed!=il || p.size()<sl || p.compare(p.size()-sl,sl,suffix)) {errno=EINVAL;return -1;}
 struct stat st{}; if(fstat(fd,&st)) return -1;
 if(compact) { htp_mix_compact::file_header h{};
   if(real_pread()(fd,&h,sizeof h,0)!=sizeof h || !htp_mix_compact::valid_header(h,h.k,h.n,st.st_size) || h.data_bytes!=n || n%4096) {errno=EINVAL;return -1;}
 } else { header h{};
   if(real_pread()(fd,&h,sizeof h,0)!=sizeof h || memcmp(h.magic,"HTPQ4T1\0",8) || h.version!=1 || h.type!=2 || !h.k || !h.n || h.k%32 || h.n%32 || h.k/32>UINT64_MAX/(h.n/32) || (h.k/32)*(h.n/32)>UINT64_MAX/576 || h.bytes!=(h.k/32)*(h.n/32)*576 || h.bytes!=n || n%4096 || st.st_size!=(off_t)(4096+n)) {errno=EINVAL;return -1;}
 }
 void *buf=nullptr;
 { std::lock_guard<std::mutex> lock(mu); auto it=layers.find(il);
   if(it==layers.end() || active.load()!=il || it->second.bytes>arena_bytes || n>arena_bytes-it->second.bytes) {errno=ENOMEM;return -1;}
   // Validated tensor sizes are 4096-aligned, so each next offset is aligned.
   buf=(char*)pool[it->second.slot].base+it->second.bytes;
   it->second.bytes+=n; it->second.items.push_back({buf,dst,n,name}); }
 int direct=open(path,O_RDONLY|O_DIRECT|O_CLOEXEC); if(direct<0) return -1;
 struct stat ds{}; if(fstat(direct,&ds) || ds.st_dev!=st.st_dev || ds.st_ino!=st.st_ino || ds.st_size!=st.st_size || ds.st_mtim.tv_sec!=st.st_mtim.tv_sec || ds.st_mtim.tv_nsec!=st.st_mtim.tv_nsec || ds.st_ctim.tv_sec!=st.st_ctim.tv_sec || ds.st_ctim.tv_nsec!=st.st_ctim.tv_nsec) {close(direct);errno=ESTALE;return -1;}
 bool ok=true; int saved=0;
 for(size_t pos=0;pos<n;pos+=chunk) { size_t count=std::min(chunk,n-pos); int64_t b=tick(); ssize_t got;
   do {got=real_pread()(direct,(char*)buf+pos,count,4096+pos);} while(got<0&&errno==EINTR);
   int64_t e=tick(); fprintf(stderr,"SPLIT_INTERVAL phase=read layer=%d tensor=%s begin_us=%lld end_us=%lld bytes=%zu ok=%d\n",il,name.c_str(),(long long)b,(long long)e,count,got==(ssize_t)count);
   if(got!=(ssize_t)count) {ok=false;saved=got<0?errno:EIO;break;}
 }
 close(direct); if(!ok) {errno=saved;return -1;}
 if(!complete_tensor(il,buf,dst,n)) {errno=EINVAL;return -1;}
 fprintf(stderr,"SPLIT_TENSOR layer=%d tensor=%s bytes=%zu ok=1\n",il,name.c_str(),n);
 return n;
}
// Valid only until the layer is finished; caller validates synchronously before returning.
extern "C" __attribute__((visibility("default"))) const void *staged_pending_source(void *dst,size_t n) {
 std::lock_guard<std::mutex> lock(mu); int il=active.load(); auto it=layers.find(il); if(it==layers.end() || it->second.finishing) return nullptr;
 const void *found=nullptr; for(const auto &x:it->second.items) if(x.dst==dst && x.size==n && x.ready) {if(found)return nullptr;found=x.src;} return found;
}
extern "C" ssize_t pread(int fd,void *dst,size_t n,off_t off){return transfer(fd,dst,n,off);}
extern "C" ssize_t __pread_chk(int fd,void *dst,size_t n,off_t off,size_t cap){if(n>cap){errno=EOVERFLOW;return -1;}return transfer(fd,dst,n,off);}
