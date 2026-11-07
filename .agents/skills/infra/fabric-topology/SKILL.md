---
name: fabric-topology
description: "Use when a rented node's interconnect matters: SXM versus NVL, NVLink lanes, NVLS multicast. Decides whether the box you bought can carry the collective the design assumes."
version: 1.0.0
---

# Name the fabric before the node goes into any argument

H200 SXM → NVSwitch board, every pair `NV18`
H200 NVL → PCIe/NVLink-bridge variant, 143 GB, sm90, no NVSwitch
`NV18` between every pair → the shape an eight-GPU benchmark needs
`SYS` / `PHX` in the matrix → a PCIe hop; a number from that node describes the switch, not the model
a 4-GPU slice of an SXM board → may not expose NVLink multicast ← MEASURED; read the matrix before trusting a slice
an "8 GPU" offer that boots 8 devices → a different purchase from one that boots 4 twice; count devices before the job

```bash
nvidia-smi -L                 # how many devices the instance really gave you
nvidia-smi topo -m            # NV18 = 18 NVLink lanes
NCCL_DEBUG=INFO <job> 2>&1 | grep -iE "nvls|multicast|via P"
```

`NVLS multicast support is available on dev N` → a capability line, not a usage line; NCCL may still pick a ring that never uses it
report capability and measured number as two separate facts

## Depth

batched-launch timing, the flat-latency finding, and how to quote a collective number: `references/measuring-a-collective.md`
the per-fabric, per-world collective floor and what it replaced: `references/collective-floor-per-fabric.md`
