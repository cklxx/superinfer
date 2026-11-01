# NCU counters: platform blocker (applies to /data/tmp/si-moe-ncu and -v2)

2026-11-01, si-moe. This is a separate note because both NCU bundles are frozen
(SHA256SUMS `a07c34b7…`, `074db1b3…`). Read it together with their README.md
and handoff.

## What happened on run 25 (Vast 4xH200 container)

- MEASURED, `/data/tmp/run25/pull/out/out/ncu-counters-r2/query-metrics.txt`:
  `==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access
  NVIDIA GPU Performance Counters on the target device 0.`
- NCU version: 2026.3.1.0 (build 38829034), from `ncu-version.txt`.
- MEASURED on the node by the coordinator; the output was not pulled:
  - `/proc/driver/nvidia/params` showed `RmProfilingAdminOnly: 1`;
  - the container ran as root but without `CAP_SYS_ADMIN`.
- The NVIDIA driver allows counter access only to admin processes when
  `RmProfilingAdminOnly=1`. Inside a container, "admin" means
  `CAP_SYS_ADMIN`; uid 0 alone is not enough.
- The Vast renter cannot change either setting. **Counters cannot be read on
  this platform with any bundle revision.**
- Not affected: nsys/CUPTI kernel tracing. Runs 10–25 used it without this
  permission. Only hardware performance counters (NCU, CUPTI profiling/range
  API) are blocked.

## Bundle defect to fix in any next NCU revision

- `driver.sh:82–87` greps `query-metrics.txt` for each metric. When the query
  is denied, it logs `UNSUPPORTED metric smsp__inst_executed.sum`
  (`ncu-counters-r2/status.log`). The real cause was permission, not metric
  support.
- Fix: before the metric grep, look for `ERR_NVGPUCTRPERM` in the query output.
  If present, log `PLATFORM-BLOCKED counters: ERR_NVGPUCTRPERM`, copy
  `/proc/driver/nvidia/params` (the `RmProfiling*` lines) and `/proc/self/status`
  (`CapEff`), then exit before installing or starting the server.
- This saves the server start (≤550 s safe + ≤300 s communication) on a
  blocked host.

## Host required

Either one of these is enough:

1. **Host driver with unrestricted profiling.** Set
   `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in
   `/etc/modprobe.d/`, then reload the driver or reboot. Check that
   `/proc/driver/nvidia/params` shows `RmProfilingAdminOnly: 0`. Any user,
   including an unprivileged container, can then profile.
2. **Container with `CAP_SYS_ADMIN`**: `docker run --cap-add SYS_ADMIN …` or
   `--privileged`, or a full VM/bare-metal instance where we are root on the
   host kernel. Check that `CapEff` in `/proc/self/status` has bit 21 set
   (`capsh --decode=$CapEff` lists `cap_sys_admin`).

Standard Vast container offers meet neither. A host must be a VM/bare-metal
offer, or a provider that documents either setting.

## Preflight before renting time for counters (≤1 min, before any setup)

```bash
grep RmProfiling /proc/driver/nvidia/params
grep CapEff /proc/self/status
ncu --query-metrics --devices 0 2>&1 | grep -m1 -E 'ERR_NVGPUCTRPERM|^Device'
```

Go only if `RmProfilingAdminOnly: 0` or `cap_sys_admin` is present, **and** the
`ncu` query prints no `ERR_NVGPUCTRPERM`. The last check is the real test.

## Status of the counter question

- No accepted H200 counters exist. The MEASURED counter column stays empty.
  Unknown is not zero.
- Bandwidth figures computed from stamps or nsys remain MODEL/derived. Do not
  relabel them as counters.
