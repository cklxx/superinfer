"""Serving pre-routes window: kernels around shared W13 Humming and the router.
Read-only over nsys sqlite; python -I window.py TRACE.sqlite [layer_index]"""
import sqlite3, sys
f = sys.argv[1]; want = int(sys.argv[2]) if len(sys.argv) > 2 else 40
c = sqlite3.connect(f'file:{f}?mode=ro', uri=True)
rows = c.execute('''select k.start,k.end,s.value,k.streamId,k.gridX,k.blockX,k.dynamicSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL k
  join StringIds s on s.id=k.shortName where k.deviceId=0 order by k.start''').fetchall()
rings = [i for i, r in enumerate(rows) if r[2] == 'w13_ring']
i = rings[want]
tk = [j for j in range(i - 15, i) if rows[j][2] == '_dsv4_topk_kernel'][-1]
anchor = rows[tk][1]
for r in rows[i - int(sys.argv[3] if len(sys.argv)>3 else 22):i + int(sys.argv[4] if len(sys.argv)>4 else 6)]:
    print(f"{(r[0]-anchor)/1e3:8.2f} {(r[1]-anchor)/1e3:8.2f} {(r[1]-r[0])/1e3:6.2f} s{r[3]:<3} g{r[4]:<4} b{r[5]:<4} smem{r[6]:<7} {r[2][:70]}")
