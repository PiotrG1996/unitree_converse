#!/bin/bash
# Keeps the robot's Wi-Fi online. Runs as root (wifi-watchdog.service).
#
# Every CHECK_INTERVAL seconds it tests real internet access *through wlan0*
# (ping two anycast resolvers, then an HTTP check). NetworkManager only notices
# a dropped association; the rtl8852bu USB driver can also stay "connected"
# while passing no traffic, which NM never repairs. After FAILS_PER_STEP
# consecutive failures it escalates, one step at a time:
#   1. rescan, then bring up the best known, autoconnect-enabled network in range
#   2. Wi-Fi radio off/on
#   3. reload the Wi-Fi driver module
# then waits COOLDOWN seconds and starts over. Any success resets everything.
#
# Not `nmcli device connect`: on NetworkManager 1.22 it fails with "A 'wireless'
# setting is required if no AP path was given" whenever no known network is in
# NM's scan list, which is exactly the case at boot (radio just switched on) and
# after the network drops. Step 1 rescans first, then names the profile.
#
# NetworkManager only chooses by autoconnect priority when it connects; once on
# a network it stays there even when a higher-priority one comes into range.
# So, while online, every PREFER_INTERVAL seconds it rescans and switches to
# the highest-priority known network in range (e.g. "RoboticsGap Systems") if
# that beats the current one. A switch that doesn't give internet within 45 s
# goes back to the previous network, and that profile is skipped for
# PREFER_BACKOFF seconds (wrong password, weak signal). PREFER_INTERVAL=0
# turns this off. Each rescan pauses Wi-Fi traffic briefly, hence 5 minutes.
#
# DRY_RUN=1 only prints the actions.

IFACE="${WIFI_IFACE:-wlan0}"
DRIVER="${WIFI_DRIVER:-8852bu}"
CHECK_INTERVAL="${CHECK_INTERVAL:-20}"
FAILS_PER_STEP="${FAILS_PER_STEP:-3}"
COOLDOWN="${COOLDOWN:-120}"
PREFER_INTERVAL="${PREFER_INTERVAL:-300}"
PREFER_BACKOFF="${PREFER_BACKOFF:-1800}"
BOOT_GRACE="${BOOT_GRACE:-30}"
PING_HOSTS="1.1.1.1 8.8.8.8"
HTTP_CHECK="http://connectivity-check.ubuntu.com/"   # answers 204

log() { echo "wifi_watchdog: $*"; }
run() {
    log "action: $*"
    [ -n "$DRY_RUN" ] || "$@"
}

online() {
    ip link show "$IFACE" >/dev/null 2>&1 || return 1
    for host in $PING_HOSTS; do
        ping -I "$IFACE" -c 1 -W 3 "$host" >/dev/null 2>&1 && return 0
    done
    [ "$(curl --interface "$IFACE" -s -o /dev/null -w '%{http_code}' -m 6 "$HTTP_CHECK")" = 204 ]
}

# Known Wi-Fi profiles with autoconnect=yes, highest priority first.
known_profiles() {
    nmcli -t -f NAME,TYPE,AUTOCONNECT,AUTOCONNECT-PRIORITY con show |
        awk -F: '$2 == "802-11-wireless" && $3 == "yes" {print $4 ":" $1}' |
        sort -t: -k1,1nr | cut -d: -f2-
}

try_known_networks() {
    nmcli dev wifi rescan ifname "$IFACE" >/dev/null 2>&1
    sleep 5
    local visible
    visible="$(nmcli -t -f SSID dev wifi list ifname "$IFACE" --rescan no 2>/dev/null)"
    while IFS= read -r profile; do
        [ -n "$profile" ] || continue
        ssid="$(nmcli -g 802-11-wireless.ssid con show "$profile" 2>/dev/null)"
        if grep -Fxq -- "$ssid" <<<"$visible"; then
            run timeout 45 nmcli con up id "$profile" ifname "$IFACE" && online && return 0
        else
            log "known network '$profile' ($ssid) not in range"
        fi
    done <<<"$(known_profiles)"
    return 1
}

profile_priority() {
    local prio
    prio="$(nmcli -g connection.autoconnect-priority con show "$1" 2>/dev/null)"
    [[ "$prio" =~ ^-?[0-9]+$ ]] && echo "$prio" || echo 0
}

# Switch to a higher-priority known network in range, if there is one.
declare -A PREFER_FAILED_UNTIL
prefer_best_network() {
    local active active_prio now visible profile prio ssid
    active="$(nmcli -g GENERAL.CONNECTION dev show "$IFACE" 2>/dev/null)"
    [ -n "$active" ] || return 0
    active_prio="$(profile_priority "$active")"
    now="$(date +%s)"
    nmcli dev wifi rescan ifname "$IFACE" >/dev/null 2>&1
    sleep 5
    visible="$(nmcli -t -f SSID dev wifi list ifname "$IFACE" --rescan no 2>/dev/null)"
    while IFS= read -r profile; do
        [ -n "$profile" ] || continue
        [ "$profile" != "$active" ] || return 0            # already on the best one in range
        prio="$(profile_priority "$profile")"
        [ "$prio" -gt "$active_prio" ] || return 0          # nothing better than the current one
        [ "${PREFER_FAILED_UNTIL[$profile]:-0}" -le "$now" ] || continue
        ssid="$(nmcli -g 802-11-wireless.ssid con show "$profile" 2>/dev/null)"
        grep -Fxq -- "$ssid" <<<"$visible" || continue
        log "preferred network '$profile' ($ssid, priority $prio) in range; switching from '$active' (priority $active_prio)"
        if run timeout 45 nmcli con up id "$profile" ifname "$IFACE" && { [ -n "$DRY_RUN" ] || online; }; then
            log "switched to '$profile'"
            return 0
        fi
        PREFER_FAILED_UNTIL[$profile]=$((now + PREFER_BACKOFF))
        log "switch to '$profile' failed; back to '$active', not retrying it for ${PREFER_BACKOFF}s"
        run timeout 45 nmcli con up id "$active" ifname "$IFACE"
        return 1
    done <<<"$(known_profiles)"
}

reload_driver() {
    run modprobe -r "$DRIVER"
    sleep 3
    run modprobe "$DRIVER"
    sleep 15   # USB re-enumeration + NM autoconnect
}

main() {
fails=0
step=0
was_online=1
last_prefer=0
log "watching $IFACE (driver $DRIVER), check every ${CHECK_INTERVAL}s, prefer check every ${PREFER_INTERVAL}s"

# Boot: give NetworkManager's own autoconnect BOOT_GRACE seconds, then bring
# Wi-Fi up ourselves instead of waiting for the first failures. Stepping in
# sooner restarts an activation NM already has under way.
run nmcli radio wifi on
for _ in $(seq 30); do
    ip link show "$IFACE" >/dev/null 2>&1 && break
    sleep 2
done
for _ in $(seq "$((BOOT_GRACE / 2))"); do
    [ "$(nmcli -g GENERAL.STATE dev show "$IFACE" 2>/dev/null | cut -d' ' -f1)" = 100 ] && break
    sleep 2
done
if [ "$(nmcli -g GENERAL.STATE dev show "$IFACE" 2>/dev/null | cut -d' ' -f1)" != 100 ]; then
    try_known_networks
fi
log "$IFACE: $(nmcli -g GENERAL.CONNECTION dev show "$IFACE" 2>/dev/null || echo down)"
while true; do
    if online; then
        [ "$was_online" = 1 ] || log "internet via $IFACE restored"
        fails=0; step=0; was_online=1
        if [ "$PREFER_INTERVAL" -gt 0 ] && [ $(( $(date +%s) - last_prefer )) -ge "$PREFER_INTERVAL" ]; then
            last_prefer="$(date +%s)"
            prefer_best_network
        fi
        sleep "$CHECK_INTERVAL"
        continue
    fi

    fails=$((fails + 1))
    [ "$was_online" = 0 ] || log "no internet via $IFACE ($(nmcli -g GENERAL.CONNECTION dev show "$IFACE" 2>/dev/null))"
    was_online=0
    if ! ip link show "$IFACE" >/dev/null 2>&1; then
        log "$IFACE is missing: the driver has hung"
        reload_driver
        continue
    fi
    if [ $((fails % FAILS_PER_STEP)) -ne 0 ]; then
        sleep "$CHECK_INTERVAL"
        continue
    fi

    step=$((step + 1))
    case "$step" in
        1) try_known_networks ;;
        2) run nmcli radio wifi off; sleep 5; run nmcli radio wifi on; sleep 15 ;;
        3) reload_driver ;;
        *) log "all recovery steps failed; retrying in ${COOLDOWN}s"
           step=0
           sleep "$COOLDOWN" ;;
    esac
    sleep 5
done
}

# Sourcing the script (tests) defines the functions without starting the loop.
[ "${BASH_SOURCE[0]}" != "$0" ] || main
