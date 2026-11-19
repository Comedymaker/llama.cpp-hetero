# 2026-11-19 精度补偿端侧示例

这是 HumanEval/002 自然生成 128 token 的三路源码快照。保留了原实验的路径层级、运行脚本和实测二进制指纹；没有附带权重、训练检查点或预编译库。

| 路径 | 实测前端 | 端侧运行入口 | 生成速度 |
| --- | --- | --- | ---: |
| 直接补位 | `llama-zx-bits` | `run_direct_r2.sh` | 9.613 t/s |
| 两级动态 2-bit 补偿 | `llama-zx-fresh` | `run_natural_residual.sh two` | 6.155 t/s |
| 三级动态 2-bit 补偿 | `llama-zx-fresh` | `run_natural_residual.sh three` | 6.775 t/s |

## 从哪里读代码

- [动态前端与逐投影门控](src/mobiquant-shard-projection-phone-20261118/threeway-natural-r1/frontend)：两级／三级共用，主机按门控选择残差，两级用 1024 B 槽、不允许第三级，三级用 1280 B 槽。两路都不是旧 R18 的 2.5-bit 双 HMX 实验。
- [动态补偿主机读取](src/mobiquant-shard-projection-phone-20261118/third-stage-phone-r1/host) 和 [HVX／HMX 后端](src/mobiquant-shard-projection-phone-20261118/third-stage-hvx-r1/backend/htp)：分别处理补偿载荷的读入、DSP DMA、向量解码和融合后单次 HMX。
- [直接补位前端](src/mobiquant-shard-projection-phone-20261118/threeway-natural-r1/direct-frontend) 和 [universal-r3 运行库源码](src/sevenb-shared-k-20261111/universal-r3/runtime)：包括原嵌套补位的读取及专用解码。测速指纹对应 `run_direct_r2.sh`，不是旧 `run_natural_direct.sh` 的前端。
- [原始运行脚本及指纹](src/mobiquant-shard-projection-phone-20261118/threeway-natural-r1)：`results/{direct,two,three}/provenance.sha256` 是原手机二进制、输入及相关权重清单的指纹。子目录中的 `memory.txt` 保存采样结果。顶层 `files.sha256.csv` 是本次导出文件的校验清单。

## 构建与运行限制

这是源码归档，不是独立的 CMake target，也没有改仓库的 build 配置。原构建脚本保留原实验的容器挂载名称：`/queue` 是带同版本私有接口和已有 Ninja 对象的 llama.cpp 构建树，`/src` 对应实验源码集合，`/gate` 提供门控接口，`/work`、`/old` 及 `/prev` 提供此前运行库和对象。动态版 Hexagon DSP 的替换脚本为 `src/autoround-v2-q2-residual2-selected-20261117/runtime-r3b/build-dsp.sh`，其中 `/new` 用向量版 `third-stage-hvx-r1`。Android 前端使用 NDK r29，DSP 为 Hexagon v79。原运行脚本依赖手机端模型文件、门控和补偿包，不能只靠本目录直接启动。

本归档核对了源码文件复制前后的哈希，并保留了手机运行指纹；未在此目录重新编译，也不宣称任意基础提交都可得到逐字节相同的二进制。
