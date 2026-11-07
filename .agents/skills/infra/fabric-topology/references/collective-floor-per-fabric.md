# Which collective is fastest on which fabric

## The fabric changes which collective is fastest

| world, fabric | fastest measured | the loser on that node |
|---|---|---|
| 4 PEs, H200 NVL, no NVLS | oneshot **3.874 µs** (min 3.856) | nvls unavailable |
| 4 PEs, NVSwitch with NVLS | oneshot **3.936 µs** | nvls 4.374 µs |
| 8 PEs, NV18 NVSwitch | nvls **4.543 µs** | oneshot 7.537 µs |

← MEASURED(10,240 B, 40 tiles of 1x128 bf16, 81 chained launches, p50 over 20 rounds of the slowest PE)

alpha is a property of node AND world AND implementation together → an alpha borrowed from another world and another implementation is wrong twice
the path is selectable at run time → measure the variants on the node you rented
the older NCCL reading on the same payload was **34.68 µs** ← MEASURED(8xH200 NV18, NVLS available, 500 back-to-back, CUDA events) — which is why collective count was once the objective function and no longer is

