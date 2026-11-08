---
name: fabric-topology
description: "Use when a rented node's interconnect matters: SXM versus NVL, NVLink lanes, NVLS multicast. Decides whether the box you bought can carry the collective the design assumes."
version: 1.0.0
---

# Look at `nvidia-smi topo -m` first: `SYS`/`PHX` means the collective number describes PCIe, and on NV18 the fastest path is nvls at 4.543 µs against oneshot's 7.537 µs ← MEASURED

`NV18` between every pair → an NVSwitch board, the shape an eight-GPU benchmark needs.
`SYS` / `PHX` in the matrix → a PCIe hop; a number from that node describes the switch, not the model.
H200 NVL → no NVSwitch; a collective measured on it is a PCIe/NVLink-bridge number, not an SXM number.
A 4-GPU slice of an SXM board → may not expose NVLink multicast ← MEASURED; read the matrix before trusting a slice.
An "8 GPU" offer that boots 8 devices → a different purchase from one that boots 4 twice; count devices before the job.

```bash
nvidia-smi -L                 # how many devices the instance really gave you
nvidia-smi topo -m            # NV18 = 18 NVLink lanes
NCCL_DEBUG=INFO <job> 2>&1 | grep -iE "nvls|multicast|via P"
```

Fastest measured collective is a property of fabric AND world → the full per-fabric floor is in the reference; a number from another row is not this node's floor.

## Trap

`NVLS multicast support is available on dev N` reads as a measurement → it is a capability line; NCCL can still choose a ring that never uses it, so report capability and measured µs as two facts.
An alpha borrowed from another world or another implementation is wrong twice → few-rank collectives do not get faster with fewer ranks, and a 2-GPU number does not extrapolate to one card.

## Boundary

Any `SYS`/`PHX` hop where the design assumes NVSwitch → change the box or the design; do not tune the collective.
Fastest path selectable at run time → measure nvls and oneshot on the node you rented; a borrowed number is a re-derivation on the next box, which costs another rental.

## Depth

batched-launch timing, the flat-latency finding, and how to quote a collective number: `references/measuring-a-collective.md`
the per-fabric, per-world collective floor and what it replaced: `references/collective-floor-per-fabric.md`
