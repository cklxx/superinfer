# Three counts that separate pushed from merged

## Pushed is not merged

a clean double push says nothing about whether the newest work is on main → answer with three counts from one shell
`git rev-list --count --since='10 hours ago' main`
`git rev-list --count --since='10 hours ago' --all --not main`
branches still ahead
MEASURED: **0** commits on main in 11 hours against **11** on other branches and **92** branches ahead — everything pushed, none of it on main

