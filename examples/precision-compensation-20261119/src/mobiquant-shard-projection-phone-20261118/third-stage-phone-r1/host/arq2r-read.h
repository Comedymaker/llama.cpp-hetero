#pragma once
#include "arq2-read.h"
#include "second_only_pack.h"
#include <algorithm>
#include <ctime>

namespace arq2r {
constexpr uint32_t absent=UINT32_MAX, tile_bytes=256;
#pragma pack(push,1)
struct header { char magic[8]; uint32_t version,bits,group,tile_bytes,stage; uint64_t k,n,payload; };
#pragma pack(pop)
static_assert(sizeof(header)==52,"AR2R disk header ABI");
struct layout { size_t tiles,map_bytes,selected,records,total; };
// Masks 0..3 retain the original ABI, including second-only recoding.
inline size_t packed_stages(unsigned mask) {
    return mask < 4 ? (mask == 1 ? 1 : (mask ? 2 : 0)) :
        size_t((mask & 1) != 0) + size_t((mask & 2) != 0) + size_t((mask & 4) != 0);
}
inline bool plan(uint64_t k,uint64_t n,const uint8_t mask[32],layout &out) {
    if(!mask||!k||!n||k%32||n%32||(k/32)>SIZE_MAX/(n/32))return false;
    const size_t tiles=size_t(k/32)*size_t(n/32);
    if(!tiles||tiles%32||tiles>(SIZE_MAX-127)/4)return false;
    size_t heads=0,stages=0;for(unsigned s=0;s<32;s++){if(mask[s]>7)return false;heads+=mask[s]!=0;stages+=packed_stages(mask[s]);}
    const size_t map=(tiles*4+127)&~size_t(127),per=tiles/32;
    if(per>SIZE_MAX/(stages?stages:1))return false;
    const size_t records=per*stages;
    if(records>(SIZE_MAX-map)/tile_bytes || map+records*tile_bytes>UINT32_MAX)return false;
    out={tiles,map,per*heads,records,map+records*tile_bytes};return true;
}
inline bool same(const struct stat&a,const struct stat&b) {
    return a.st_dev==b.st_dev&&a.st_ino==b.st_ino&&a.st_size==b.st_size&&
       a.st_mtim.tv_sec==b.st_mtim.tv_sec&&a.st_mtim.tv_nsec==b.st_mtim.tv_nsec&&
       a.st_ctim.tv_sec==b.st_ctim.tv_sec&&a.st_ctim.tv_nsec==b.st_ctim.tv_nsec;
}
inline uint64_t micros(timespec a,timespec b) { return uint64_t((int64_t(b.tv_sec)-int64_t(a.tv_sec))*1000000+(int64_t(b.tv_nsec)-int64_t(a.tv_nsec))/1000); }
inline bool read_selected(const char *dir,const char *name,uint64_t k,uint64_t n,bool column_head,
        const uint8_t mask[32],void *dst,size_t capacity,layout &l,uint64_t &read_us,uint64_t &copy_us,uint64_t &read_bytes) {
    read_us=copy_us=read_bytes=0;
    if(!dir||!*dir||!name||!dst||!plan(k,n,mask,l)||capacity<l.total)return false;
    const char *receipt=getenv("LLAMA_ARQ2R_VERIFIED_MANIFEST_SHA");
    if(!receipt||strlen(receipt)!=64)return false;
    for(const char*p=receipt;*p;++p)if(!((*p>='0'&&*p<='9')||(*p>='a'&&*p<='f')))return false;
    const size_t kt=size_t(k/32),nt=size_t(n/32),axis=column_head?kt:nt;
    const size_t segment=(l.tiles/32)*tile_bytes;
    constexpr size_t input_chunk=128*1024, scratch_bytes=768*1024;
    if(axis%32 || segment%4096 || l.map_bytes>256*1024)return false;
    bool need[3]={false,false,false}; for(unsigned s=0;s<32;s++)for(unsigned j=0;j<3;j++)need[j]|=(mask[s]&(1u<<j))!=0;
    int meta[3]={-1,-1,-1},fd[3]={-1,-1,-1}; struct stat before[3]{},direct[3]{};
    bool ok=true;
    for(unsigned j=0;j<3&&ok;j++)if(need[j]) {
        const std::string path=std::string(dir)+"/"+name+".stage"+std::to_string(j+1)+".ar2r";
        meta[j]=open(path.c_str(),O_RDONLY); header h{};
        ok=meta[j]>=0&&fstat(meta[j],&before[j])==0&&arq2::full_pread(meta[j],&h,sizeof(h),0)&&
           !memcmp(h.magic,"AR2R1\0\0\0",8)&&h.version==1&&h.bits==2&&h.group==32&&h.tile_bytes==256&&h.stage==j+1&&
           h.k==k&&h.n==n&&h.payload==l.tiles*tile_bytes&&before[j].st_size==off_t(4096+h.payload);
        if(ok)fd[j]=open(path.c_str(),O_RDONLY|O_DIRECT);
        if(fd[j]<0||fstat(fd[j],&direct[j])!=0||!same(before[j],direct[j]))ok=false;
    }
    void *scratch=nullptr;if(ok&&posix_memalign(&scratch,4096,scratch_bytes)!=0)ok=false;
    auto *b=static_cast<uint8_t*>(scratch);auto *out=static_cast<uint8_t*>(dst);
    size_t head_offset[32]={},heads=0;uint32_t ord[32]={};
    for(unsigned s=0;s<32;s++) {head_offset[s]=l.map_bytes+heads;heads+=packed_stages(mask[s])*segment;}
    if(ok) {
        std::memset(b+3*input_chunk,0xff,l.map_bytes);
        for(size_t t=0;t<l.tiles;t++) {
            const size_t coord=column_head?t%kt:t/kt;const unsigned s=unsigned(coord/(axis/32));
            const uint32_t value=mask[s]?uint32_t(head_offset[s]+size_t(ord[s]++)*packed_stages(mask[s])*tile_bytes)|(mask[s]<4?(mask[s]==1?1:2):(16|mask[s])):absent;
            std::memcpy(b+3*input_chunk+t*4,&value,4);
        }
        for(unsigned s=0;s<32;s++)if(mask[s]&&ord[s]!=l.tiles/32)ok=false;
        if(ok)std::memcpy(out,b+3*input_chunk,l.map_bytes);
        for(unsigned s=0;ok&&s<32;s++)if(mask[s])for(size_t at=0;ok&&at<segment;) {
            const size_t len=std::min(input_chunk,segment-at);timespec t0{},t1{},t2{};clock_gettime(CLOCK_MONOTONIC,&t0);
            for(unsigned j=0;j<3&&ok;j++)if(mask[s]&(1u<<j))
                ok=arq2::full_pread(fd[j],b+j*input_chunk,len,off_t(4096+size_t(s)*segment+at));
            clock_gettime(CLOCK_MONOTONIC,&t1);
            if(ok&&mask[s]==1)std::memcpy(out+head_offset[s]+at,b,len);
            if(ok&&(mask[s]==2||mask[s]==3)) {
                uint8_t *packed=b+3*input_chunk;
                for(size_t i=0;i<len/tile_bytes;i++) {
                    if(mask[s]==3) {std::memcpy(packed+i*512,b+i*256,256);std::memcpy(packed+i*512+256,b+input_chunk+i*256,256);}
                    else for(size_t j=0;j<tile_bytes;j++) { const auto pair=shard_projection_phone::pack_second_only(b[ input_chunk+i*256+j]); packed[i*512+j]=pair.first; packed[i*512+256+j]=pair.second; }
                }
                std::memcpy(out+head_offset[s]+at*2,packed,len*2);
            }
            if(ok&&mask[s]>=4) {
                uint8_t *packed=b+3*input_chunk; const size_t count=packed_stages(mask[s]);
                for(size_t i=0;i<len/tile_bytes;i++) {
                    size_t p=0;
                    for(unsigned j=0;j<3;j++)if(mask[s]&(1u<<j))
                        std::memcpy(packed+(i*count+p++)*tile_bytes,b+j*input_chunk+i*tile_bytes,tile_bytes);
                }
                std::memcpy(out+head_offset[s]+at*count,packed,len*count);
            }
            clock_gettime(CLOCK_MONOTONIC,&t2);
            read_us+=micros(t0,t1);copy_us+=micros(t1,t2);if(ok)read_bytes+=len*((mask[s]&1?1:0)+(mask[s]&2?1:0)+(mask[s]&4?1:0));at+=len;
        }
    }
    for(unsigned j=0;j<3;j++)if(need[j]) {struct stat after{};if(ok)ok=fstat(fd[j],&after)==0&&same(before[j],after);}
    free(scratch);for(unsigned j=0;j<3;j++){if(fd[j]>=0)close(fd[j]);if(meta[j]>=0)close(meta[j]);}return ok;
}
}
