#pragma once
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <numeric>

// ETRAJ002, little-endian: header magic + H,F,K; records: 9 int32 metadata,
// h[H], gate[F], guidance[H], top ids[K], probabilities[K], omitted mass.
struct trajectory_writer {
    static constexpr int K = 32;
    int fd = -1; size_t count = 0;
    ~trajectory_writer() { if (fd >= 0) ::close(fd); }
    bool bytes(const void * p, size_t n) {
        const char * s = static_cast<const char *>(p);
        while (n) { ssize_t k = ::write(fd, s, n); if (k < 0 && errno == EINTR) continue; if (k <= 0) return false; s += k; n -= size_t(k); }
        return true;
    }
    bool open_new(const char * path, const std::vector<uint8_t> & mask) {
        const std::string sidecar = std::string(path) + ".eog";
        int sidefd = ::open(sidecar.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (sidefd < 0) return false;
        bool side_ok = true;
        for (size_t i=0; i<mask.size() && side_ok; ++i) if (mask[i]) {
            uint32_t id = uint32_t(i);
            unsigned char b[4] = {static_cast<unsigned char>(id), static_cast<unsigned char>(id >> 8), static_cast<unsigned char>(id >> 16), static_cast<unsigned char>(id >> 24)};
            size_t off = 0;
            while (off < 4) { ssize_t n = ::write(sidefd, b+off, 4-off); if (n < 0 && errno == EINTR) continue; if (n <= 0) { side_ok=false; break; } off += size_t(n); }
        }
        if (::fsync(sidefd) != 0) side_ok = false;
        if (::close(sidefd) != 0) side_ok = false;
        if (!side_ok) return false;
        fd = ::open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
        const uint32_t dims[] = {GuidedHead::H, GuidedHead::F, K};
        return fd >= 0 && bytes("ETRAJ002", 8) && bytes(dims, sizeof(dims));
    }
    bool write_record(const int32_t * meta, const std::vector<float> & h, const std::vector<float> & gate,
                      const std::vector<float> & g, const std::vector<float> & logits) {
        if (h.size()!=GuidedHead::H || gate.size()!=GuidedHead::F || g.size()!=GuidedHead::H || logits.size()<K) return false;
        for (float x : logits) if (std::isnan(x) || x == std::numeric_limits<float>::infinity()) return false;
        for (float x : h) if (!std::isfinite(x)) return false;
        for (float x : gate) if (!std::isfinite(x)) return false;
        for (float x : g) if (!std::isfinite(x)) return false;
        std::vector<int32_t> ids(logits.size()); std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin()+K, ids.end(), [&](int a,int b){ return logits[a] == logits[b] ? a < b : logits[a] > logits[b]; });
        for (int i=0; i<K; ++i) if (!std::isfinite(logits[ids[i]])) return false;
        const double mx = logits[ids[0]]; double z = 0;
        for (float x : logits) z += std::exp(double(x)-mx);
        float probs[K]; double selected = 0;
        for (int i=0; i<K; ++i) { probs[i] = float(std::exp(double(logits[ids[i]])-mx)/z); selected += probs[i]; }
        const float omitted = float(std::max(0.0, 1.0-selected));
        if (!bytes(meta, 9*sizeof(int32_t)) || !bytes(h.data(), h.size()*4) || !bytes(gate.data(), gate.size()*4) ||
            !bytes(g.data(), g.size()*4) || !bytes(ids.data(), K*4) || !bytes(probs, sizeof(probs)) || !bytes(&omitted, 4)) return false;
        ++count; return true;
    }
    bool finish() { if (fd < 0) return true; bool ok = ::fsync(fd)==0; if (::close(fd)!=0) ok=false; fd=-1; std::fprintf(stderr, "trajectory records=%zu\n", count); return ok; }
};
