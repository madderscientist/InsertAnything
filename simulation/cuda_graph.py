"""CUDA 流复用与图捕获：Warp 与 torch 共用流，供物理与观测 CUDA Graph 使用"""

from contextlib import contextmanager
from typing import Iterator

import torch
import warp as wp


# torch 缓存分配器记录内存块所属的流，Warp 流销毁后再回收会访问失效句柄，故进程内常驻复用
_BLOCKING_STREAMS: dict[tuple[str, int], torch.cuda.ExternalStream] = {}
# Warp 包装外部句柄的对象析构时会注销该句柄，已由 Warp 持有的流须复用原对象，否则原流对 Warp 失效
_WARP_STREAMS: dict[int, wp.Stream] = {}


def blocking_stream(device: str, index: int) -> torch.cuda.ExternalStream:
    key = (device, index)
    if key not in _BLOCKING_STREAMS:
        stream = wp.Stream(device)
        _WARP_STREAMS[stream.cuda_stream] = stream
        _BLOCKING_STREAMS[key] = wp.stream_to_torch(stream)
    return _BLOCKING_STREAMS[key]


def warp_stream(stream: torch.cuda.Stream) -> wp.Stream:
    known = _WARP_STREAMS.get(stream.cuda_stream)
    return wp.stream_from_torch(stream) if known is None else known


def use_warp_stream_in_torch(device: str) -> None:
    # torch 默认的空流上任何操作（含事件记录）都会与全部阻塞组流同步，使组流退化为串行；
    # 主流改用 Warp 设备流（阻塞、非默认），torch 与 warp 同序，空流只剩 Warp 的异步释放
    wp.init()
    stream = wp.get_stream(device)
    _WARP_STREAMS[stream.cuda_stream] = stream
    torch.cuda.set_stream(wp.stream_to_torch(stream))


@contextmanager
def capture_graph(device: str) -> Iterator[torch.cuda.CUDAGraph]:
    with torch.cuda.device(device):
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            yield graph
        current.wait_stream(stream)


@contextmanager
def capture_warp_graph(device: str) -> Iterator[torch.cuda.CUDAGraph]:
    with torch.cuda.device(device):
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        with wp.ScopedStream(wp.stream_from_torch(stream)):
            with torch.cuda.graph(graph, stream=stream):
                with wp.ScopedCapture(external=True, capture_mode=wp.CaptureMode.GLOBAL):
                    yield graph
        current.wait_stream(stream)
