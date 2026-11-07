# Whose spend is that, and what can this key do?

## The balance is not our ledger

a falling team balance → moves when any member's instance runs, so it is not evidence about our spend
read `vastai show user --raw` before and after, attribute only the labelled window
`total_spend` can be negative on a team account → not a refund and not an error ← MEASURED

## Key context decides what a key can do

`team_id: null` → personal context; a non-null `team_id` → team key: creates, reads and destroys team instances, never stores an SSH key
`vastai create ssh-key <pub>` on a team key → `400 Team SSH keys are not supported.`; the raw endpoint agrees (`team_ssh_keys_not_supported`) ← MEASURED
overriding `X-Vast-Team-Id` → does not lift it; the server decides from the key's own binding, so spend no calls on header variants ← MEASURED
a personal key added in the console DOES reach team instances ← MEASURED(2026-10-24, no onstart needed)
the team key still lists no keys (`show ssh-keys` → `[]`) → that empty list is NOT evidence the registration failed; only an ssh into a real instance settles it
`set api-key` overwrites `~/.config/vastai/vast_api_key` with no prompt and no backup → copy the file aside first, then read the account back with `show user`
