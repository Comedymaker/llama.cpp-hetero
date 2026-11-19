#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <map>
#include <vector>

// Merge actual monotonic intervals, never sums of overlapping worker times.
class IntervalRecorder {
    using Interval = std::pair<int64_t,int64_t>;
    std::mutex mutex_;
    std::map<std::string,std::vector<Interval>> intervals_;
    std::map<std::string,uint64_t> events_;
    static void add(std::vector<Interval> &v, int64_t b, int64_t e) {
        if(e < b) throw std::runtime_error("invalid timing interval");
        auto it=std::lower_bound(v.begin(),v.end(),b,[](const Interval &x,int64_t n){return x.second<n;});
        while(it!=v.end() && it->first<=e){b=std::min(b,it->first);e=std::max(e,it->second);it=v.erase(it);}
        v.insert(it,{b,e});
        if(v.size()>1000000) throw std::runtime_error("timing interval bound exceeded");
    }
public:
    static uint64_t intersection_us(const std::vector<Interval> &a,const std::vector<Interval> &b) {
        uint64_t us=0;size_t i=0,j=0;
        while(i<a.size()&&j<b.size()) {auto lo=std::max(a[i].first,b[j].first),hi=std::min(a[i].second,b[j].second);if(hi>lo)us+=uint64_t(hi-lo);if(a[i].second<b[j].second)++i;else ++j;}return us;
    }
    uint64_t union_us(const std::string &key) {
        std::lock_guard<std::mutex> lock(mutex_);
        uint64_t us=0; for(auto x:intervals_[key]) us+=uint64_t(x.second-x.first); return us;
    }
    void record(const char *phase,const char *kind,int64_t b,int64_t e,bool primary=true,bool full_work=true) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++events_[std::string(phase)+"/"+kind];
        add(intervals_[std::string(phase)+"/"+kind],b,e);
        if(primary) { ++events_[std::string(phase)+"/combined"]; add(intervals_[std::string(phase)+"/combined"],b,e); }
        if(full_work) { ++events_[std::string(phase)+"/full_work"]; add(intervals_[std::string(phase)+"/full_work"],b,e); }
    }
    void summary() {
        std::lock_guard<std::mutex> lock(mutex_);
        std::fprintf(stderr,"timing definitions: read=pread wall union; combined=base_execute+reader_copy+readback+copy+correction_execute+correction_readback+output_copy union; full_work=combined+selection+cpu_pack+correction_total union; read excluded from both\n");
        for(const auto &p:intervals_){uint64_t us=0;for(auto x:p.second)us+=uint64_t(x.second-x.first);std::fprintf(stderr,"timing union=%s wall_us=%llu merged_intervals=%zu events=%llu\n",p.first.c_str(),(unsigned long long)us,p.second.size(),(unsigned long long)events_[p.first]);}
        for(const char *phase:{"prompt","generation"})for(const char *work:{"combined","full_work","base_execute","correction_execute"}){const auto &read=intervals_[std::string(phase)+"/read"],&w=intervals_[std::string(phase)+"/"+work];std::fprintf(stderr,"timing intersection=%s/read&%s wall_us=%llu (exact intersection of merged intervals)\n",phase,work,(unsigned long long)intersection_us(read,w));}
    }
};
inline IntervalRecorder timing;
