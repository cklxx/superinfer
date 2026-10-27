#!/usr/bin/env bash
exec ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/data/tmp/four-run/known_hosts -o ConnectTimeout=20 -o ServerAliveInterval=30 -p 26017 root@213.5.130.36 "$@"
