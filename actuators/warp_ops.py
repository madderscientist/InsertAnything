"""执行器用 Warp 内核：在当前 torch 流上启动（可被 CUDA Graph 捕获），以及批量 6×6 对称特征分解

torch.linalg.eigh 会主机同步、不可捕获，故用循环 Jacobi 内核替代。
"""
# pyright: reportInvalidTypeForm=false, reportIndexIssue=false, reportArgumentType=false

import torch
import warp as wp

from simulation.cuda_graph import warp_stream

# from_torch 需要已初始化的运行时（独立使用、尚未建仿真时）
wp.init()
_mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float64)
SWEEPS = 10


@wp.kernel
def _jacobi6(matrices: wp.array(dtype=_mat66), values: wp.array2d(dtype=wp.float64),
             vectors: wp.array(dtype=_mat66)):
    tid = wp.tid()
    a = matrices[tid]
    v = wp.identity(n=6, dtype=wp.float64)
    for _sweep in range(SWEEPS):
        off = wp.float64(0.0)
        scale = wp.float64(0.0)
        for i in range(6):
            scale += a[i, i] * a[i, i]
            for j in range(i + 1, 6):
                off += a[i, j] * a[i, j]
        # 非对角平方和已低于对角的 1e-30（相对 1e-15），二次收敛下再扫无益
        if off <= wp.float64(1e-30) * scale:
            break
        for p in range(5):
            for q in range(p + 1, 6):
                apq = a[p, q]
                if apq != wp.float64(0.0):
                    theta = (a[q, q] - a[p, p]) / (wp.float64(2.0) * apq)
                    t = wp.float64(1.0) / (wp.abs(theta) + wp.sqrt(theta * theta + wp.float64(1.0)))
                    if theta < wp.float64(0.0):
                        t = -t
                    c = wp.float64(1.0) / wp.sqrt(t * t + wp.float64(1.0))
                    s = t * c
                    for k in range(6):
                        akp = a[k, p]
                        akq = a[k, q]
                        a[k, p] = c * akp - s * akq
                        a[k, q] = s * akp + c * akq
                    for k in range(6):
                        apk = a[p, k]
                        aqk = a[q, k]
                        a[p, k] = c * apk - s * aqk
                        a[q, k] = s * apk + c * aqk
                    for k in range(6):
                        vkp = v[k, p]
                        vkq = v[k, q]
                        v[k, p] = c * vkp - s * vkq
                        v[k, q] = s * vkp + c * vkq
    for i in range(6):
        values[tid, i] = a[i, i]
    vectors[tid] = v


def symmetric_eig(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(..., 6, 6) 对称矩阵 → 特征值 (..., 6)（未排序）与列特征向量 (..., 6, 6)；内部 float64，输出沿用输入精度"""
    if matrix.device.type != "cuda":
        values, vectors = torch.linalg.eigh(matrix.double())
        return values.to(matrix.dtype), vectors.to(matrix.dtype)
    batch = matrix.shape[:-2]
    flat = matrix.reshape(-1, 6, 6).to(torch.float64).contiguous()
    values = torch.empty(flat.shape[0], 6, dtype=torch.float64, device=matrix.device)
    vectors = torch.empty_like(flat)
    if flat.shape[0]:
        launch(_jacobi6, flat.shape[0], [wp.from_torch(flat, dtype=_mat66)],
               [wp.from_torch(values), wp.from_torch(vectors, dtype=_mat66)], matrix.device)
    return values.reshape(*batch, 6).to(matrix.dtype), vectors.reshape(*batch, 6, 6).to(matrix.dtype)


def launch(kernel: wp.Kernel, dim: int, inputs: list, outputs: list, device: torch.device) -> None:
    """排在当前 torch 流上启动 Warp 内核；优先复用已作用的 Warp 流对象（图捕获时须与开启捕获的对象一致）"""
    current = torch.cuda.current_stream(device)
    stream = wp.get_stream(str(device))
    if stream.cuda_stream != current.cuda_stream:
        stream = warp_stream(current)
    wp.launch(kernel, dim=dim, device=str(device), inputs=inputs, outputs=outputs, stream=stream)
