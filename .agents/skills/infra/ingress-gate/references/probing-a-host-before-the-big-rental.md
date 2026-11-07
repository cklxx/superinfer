# Settling a host's ingress for ten minutes of credit

## Probe before the big rental

three 1-card H200s in three regions, concurrently → **$4–5.4/h each, ~$15/h together**, settles it in ten minutes ← MEASURED
measure 1 stream, then 8–16 range streams → single-stream and aggregate differ by an order of magnitude on some hosts, and the cap can sit in the stream count rather than the NIC
slowest host → try an alternate Hugging Face endpoint or mirror before concluding the host is bad
keep the winner, destroy the other two, write the threshold into the real run's instruction

on the box, 30 s settles a host: `curl -o /dev/null -w '%{speed_download}\n' <a real weight URL>`

gate the download as its own step ? abort fires while the download is young : discovering at T+60 that the bench cannot fit
476 GB of weights costs ~9 min on a fast host and ~65 min at 121 MB/s, i.e. **$3–$22 of GPU time** ← MODEL(measured rates x measured rate card)

CN-side hosts → the GitHub release CDN stalls and a 180 s `curl` never finishes; fetch on a relay and `scp` the binary ← MEASURED(runpodctl, ~15 MB)
CN hosts for PyPI/GitHub pulls → avoid when choosing the offer ← MEASURED(2026-11-07)
