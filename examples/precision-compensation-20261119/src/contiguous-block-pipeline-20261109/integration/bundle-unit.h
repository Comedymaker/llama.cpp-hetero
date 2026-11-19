#pragma once
#include "htp-column-correction.h"
#include <array>

// Invoke after loading backends. Compare each independent result, not a sum:
// the caller is responsible for adding results in original slab order.
inline bool correction_bundle_unit() {
    ggml_backend_load_all();
    htp_column_correction_runner runner;
    for(int m:{1,3,8,31,32,33,64,128}) for(int n:{32,1024,4096,14336}) {
        std::array<std::vector<uint8_t>,4> raw;
        std::array<std::vector<float>,4> x, single, batch;
        std::vector<uint8_t> *rp[4]; const float *xp[4]; float *yp[4];
        for(int i=0;i<4;++i) {
            raw[i].resize(size_t(64)*(n/32)*18);
            for(size_t p=0;p<raw[i].size();p+=18) {
                raw[i][p]=0; raw[i][p+1]=0x24;
                for(size_t j=2;j<18;++j) raw[i][p+j]=uint8_t((p/18+j*13+i*29)%256);
            }
            x[i].resize(size_t(m)*64); single[i].resize(size_t(m)*n); batch[i].resize(size_t(m)*n);
            for(size_t j=0;j<x[i].size();++j) x[i][j]=float(int((j*31+7+i*17)%97)-48)/64.f;
            rp[i]=&raw[i]; xp[i]=x[i].data(); yp[i]=batch[i].data();
            runner.run(raw[i],xp[i],n,m,single[i].data());
        }
        for(size_t count:{size_t(1),size_t(2),size_t(3),size_t(4)}) {
            runner.run_bundle(rp,xp,n,m,yp,count);
            for(size_t i=0;i<count;++i) if(std::memcmp(single[i].data(),batch[i].data(),single[i].size()*sizeof(float))) {
                std::fprintf(stderr,"BUNDLE FAIL n=%d m=%d count=%zu slab=%zu\n",n,m,count,i); return false;
            }
        }
    }
    std::fprintf(stderr,"PASS independent column bundle bitwise: 32 shapes, counts 1/2/3/4\n");
    return true;
}
