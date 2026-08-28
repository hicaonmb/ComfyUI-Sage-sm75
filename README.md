# ComfyUI-Sage-sm75

ComfyUI 节点 **`ComfyUI-Sage-sm75`**：把流过它的模型的 attention 替换为 SageAttention 2 的 SM75（Turing/RTX 20xx）int8 后端之一

| 选项 | 后端 | 说明 |
| --- | --- | --- |
| `sageattn_qk_int8_pv_int8_cuda`（默认） | P uint8 × V INT8 tensor-core 累加，per-channel V dequant scale 折入 kernel epilogue。sm75 专属，sageattention ≥ 2.1.2。QK 前端为 per-thread 量化 + block-Hadamard 旋转 + K anchor 居中 |
| `sageattn_qk_int8_pv_fp16_cuda`  | fp16 PV，CUDA kernel，`pv_accum_dtype="fp32"` |


## 安装

1. 依赖：`sageattention >= 2.1.2`
2. 把整个 `ComfyUI-Sage-sm75` 文件夹放入 `<ComfyUI>/custom_nodes/`
3. 重启 ComfyUI，在模型加载之后插入节点 **`ComfyUI-Sage-sm75`**（分类 `SageAttention`）
