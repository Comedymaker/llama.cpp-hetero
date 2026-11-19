#pragma once
// Standalone replacement for residual-io.h; do not include both in one TU.
#include "../../dynamic-channel-resident-20261109/dynamic-runtime/dynamic_tail.h"
#include "timing.h"
#include "../../shard-column-io-opt-20261109/integration/read-plan.h"
#include "read-gather.h"
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <exception>
#ifdef __linux__
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <time.h>
#include <cstdlib>
#include <cerrno>
#endif
namespace dynamic_tail {
struct IoStats { uint64_t hits=0, misses=0, request_bytes=0, physical_requested_bytes=0, staging_copy_us=0, cache_copy_us=0, read_requests=0; };
using ReadInterval = std::function<void(uint64_t,int64_t,int64_t,size_t)>;
#ifdef __linux__
inline int64_t block_io_us(){ timespec t{}; if(clock_gettime(CLOCK_MONOTONIC,&t)) throw std::runtime_error("clock_gettime failed"); return int64_t(t.tv_sec)*1000000+t.tv_nsec/1000; }
inline size_t block_align(size_t n){if(n>SIZE_MAX-4095)throw std::overflow_error("alignment overflow");return (n+4095)&~size_t(4095);}
class ResidualIO {
    static constexpr size_t buffer_size=1024*1024;
    struct File {int fd=-1; Format fmt{}; dev_t dev{}; ino_t ino{}; off_t size{}; timespec mt{};};
    struct Job {size_t base=0,length=0,stride=0; uint8_t *result=nullptr; std::vector<GatherSlice> slices; int64_t begin=0,end=0,copy_begin=0,copy_end=0; uint64_t copy_us=0; std::exception_ptr error;};
    std::unordered_map<uint64_t,File> files_; size_t max_columns_,worker_count_,merge_gap_; IoStats stats_{}; ReadInterval logger_;
    std::vector<std::thread> workers_; std::mutex mutex_; std::condition_variable wake_,done_;
    bool stop_=false; uint64_t generation_=0; size_t next_=0,finished_=0,ack_=0; File *active_=nullptr; std::vector<Job>* jobs_=nullptr;
    static void validate(const File &f){struct stat s{};if(fstat(f.fd,&s)||s.st_dev!=f.dev||s.st_ino!=f.ino||s.st_size!=f.size||s.st_mtim.tv_sec!=f.mt.tv_sec||s.st_mtim.tv_nsec!=f.mt.tv_nsec)throw std::runtime_error("residual file identity or mtime changed");}
    void worker(){
        void *raw=nullptr; if(posix_memalign(&raw,4096,buffer_size)) raw=nullptr; uint64_t seen=0;
        for(;;){std::unique_lock<std::mutex> lock(mutex_);wake_.wait(lock,[&]{return stop_||generation_!=seen;});if(stop_)break;seen=generation_;
            for(;;){if(next_==jobs_->size())break; Job &j=(*jobs_)[next_++];File *f=active_;lock.unlock();
                try {if(!raw)throw std::runtime_error("aligned allocation failed"); j.begin=block_io_us();ssize_t n=pread(f->fd,raw,j.length,off_t(j.base));int err=errno;j.end=block_io_us();if(n<0||size_t(n)!=j.length)throw std::runtime_error("O_DIRECT pread failed or short: errno="+std::to_string(err));j.copy_begin=block_io_us();gather_slices(j.result,static_cast<const uint8_t*>(raw),j.stride,j.slices);j.copy_end=block_io_us();j.copy_us=uint64_t(j.copy_end-j.copy_begin);}catch(...){j.error=std::current_exception();}
                lock.lock();++finished_;
            } ++ack_;if(ack_==worker_count_&&finished_==jobs_->size())done_.notify_one();
        } free(raw);
    }
public:
    const char *phase="prompt";
    explicit ResidualIO(size_t workers=7,size_t cache_bytes=0,size_t max_jobs=64,ReadInterval logger={}):max_columns_(max_jobs),worker_count_(workers),merge_gap_(std::getenv("DCRCOL_READ_MERGE_GAP_KIB")?read_merge_gap():0),logger_(std::move(logger)){
        if(!workers||workers>7||cache_bytes||!max_jobs||max_jobs>256)throw std::invalid_argument("invalid IO limits or nonzero cache");
        try{for(size_t i=0;i<workers;++i)workers_.emplace_back([this]{worker();});}catch(...){{std::lock_guard<std::mutex> l(mutex_);stop_=true;}wake_.notify_all();for(auto &t:workers_)t.join();throw;}
    }
    ResidualIO(const ResidualIO&)=delete;ResidualIO& operator=(const ResidualIO&)=delete;
    ~ResidualIO(){{std::lock_guard<std::mutex> l(mutex_);stop_=true;}wake_.notify_all();for(auto &t:workers_)t.join();for(auto &f:files_)close(f.second.fd);}
    // Single caller; no concurrent mutation of the file while a fetch is active.
    Format open_tensor(uint64_t id,const std::string &path){
        if(files_.count(id))throw std::invalid_argument("duplicate tensor id");
        int h=open(path.c_str(),O_RDONLY|O_CLOEXEC);if(h<0)throw std::runtime_error("header open failed");int fd=-1;
        try{struct stat a{},b{};if(fstat(h,&a)||!S_ISREG(a.st_mode))throw std::runtime_error("invalid residual file");std::vector<uint8_t> header(header_bytes);if(pread(h,header.data(),header.size(),0)!=ssize_t(header.size()))throw std::runtime_error("short residual header");Format fmt=parse_header(header.data(),header.size());if(fmt.stride>8192||fmt.payload>SIZE_MAX-header_bytes||a.st_size<0||uint64_t(a.st_size)!=block_align(header_bytes+fmt.payload))throw std::runtime_error("invalid file size or stride");fd=open(path.c_str(),O_RDONLY|O_DIRECT|O_CLOEXEC);if(fd<0)throw std::runtime_error("O_DIRECT unavailable");if(fstat(fd,&b)||a.st_dev!=b.st_dev||a.st_ino!=b.st_ino||a.st_size!=b.st_size||a.st_mtim.tv_sec!=b.st_mtim.tv_sec||a.st_mtim.tv_nsec!=b.st_mtim.tv_nsec)throw std::runtime_error("file changed during open");files_.emplace(id,File{fd,fmt,b.st_dev,b.st_ino,b.st_size,b.st_mtim});fd=-1;close(h);return fmt;}catch(...){if(fd>=0)close(fd);close(h);throw;}
    }
    std::vector<uint8_t> fetch(uint64_t id,const std::vector<uint32_t>& columns){
        auto it=files_.find(id);if(it==files_.end())throw std::invalid_argument("unknown tensor");File &f=it->second;validate(f);
        if(columns.size()>max_columns_||columns.size()>SIZE_MAX/f.fmt.stride)throw std::invalid_argument("batch exceeds limit");
        for(size_t i=0;i<columns.size();++i)if(columns[i]>=f.fmt.K||(i&&columns[i]<=columns[i-1]))throw std::invalid_argument("columns must be sorted and unique");
        std::vector<uint8_t> result(columns.size()*f.fmt.stride);std::vector<Job> jobs;
        auto ranges=plan_reads(columns,f.fmt.K,f.fmt.stride,header_bytes,size_t(f.size),merge_gap_);
        auto mapping=map_gather(ranges,columns,f.fmt.stride,header_bytes);
        for(size_t i=0;i<ranges.size();++i) {Job j;j.base=ranges[i].base;j.length=ranges[i].length;j.stride=f.fmt.stride;j.result=result.data();j.slices=std::move(mapping[i]);jobs.push_back(std::move(j));}
        stats_.request_bytes+=result.size();stats_.misses+=columns.size();
        if(jobs.empty())return result;
        {std::lock_guard<std::mutex> l(mutex_);active_=&f;jobs_=&jobs;next_=finished_=ack_=0;++generation_;}wake_.notify_all();
        {std::unique_lock<std::mutex> l(mutex_);done_.wait(l,[&]{return finished_==jobs.size()&&ack_==worker_count_;});}
        for(auto &j:jobs){++stats_.read_requests;stats_.physical_requested_bytes+=j.length;stats_.staging_copy_us+=j.copy_us;if(logger_&&j.begin)logger_(id,j.begin,j.end,j.length);if(j.copy_begin)timing.record(phase,"reader_copy",j.copy_begin,j.copy_end);}
        for(auto &j:jobs)if(j.error)std::rethrow_exception(j.error);
        validate(f);
        return result;
    }
    IoStats stats()const{return stats_;}
};
#else
class ResidualIO {public: explicit ResidualIO(size_t=7,size_t=0,size_t=64,ReadInterval={}){throw std::runtime_error("O_DIRECT residual IO requires Linux");} Format open_tensor(uint64_t,const std::string&){throw std::runtime_error("O_DIRECT residual IO requires Linux");} std::vector<uint8_t> fetch(uint64_t,const std::vector<uint32_t>&){throw std::runtime_error("O_DIRECT residual IO requires Linux");} IoStats stats()const{return {};}};
#endif
}
