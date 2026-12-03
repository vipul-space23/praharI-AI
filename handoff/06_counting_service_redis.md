# 06 — Counting service (Redis) (`src/counting/`)

Goal: daily site totals (IN, OUT, INSIDE, PEAK) that are **never lost and never double counted**.

```
(camera, later)  ─► EventPublisher.publish ─► Redis Stream "pc:events" ─► Consumer ─► Rules.decide ─► CountStore.apply ─► update_counts.lua (atomic)
simulate_events  ─┘                                                         └─ bad events ─► "pc:events:dead"
```
⚠️ Today only `simulate_events` publishes. Wiring `run_count` → publisher = task 7 (not done).

## Start it
```
docker compose -f deploy/docker-compose.yml up -d      # Redis (AOF on)
python -m src.tools.run_consumer                       # window 1
python -m src.tools.simulate_events --duplicates 3     # window 2 (fake events; the 3 duplicates must be ignored)
```

## `connection.py`
`connect(cfg.redis)` → `redis.Redis.from_url(url, socket_connect_timeout=5, socket_timeout=10, health_check_interval=30, retry_on_timeout=True)`.
The socket timeout must be longer than the consumer's block time (2 s).

## `events.py` — `CountEvent`
Fields: `event_id, site_id, camera_id, line_id, direction, track_id, ts`.
- `event_id = f"{camera}:{line}:{track}:{direction}:{int(ts*1000)}"` → the same crossing sent twice has the same id → counted once.
- `from_crossing(CrossingEvent, site_id)`, `to_fields()` (all strings, `ts` with 3 decimals, `v` = "1" schema version), `from_fields()` → raises `BadEvent` (missing field, bad direction, empty id).

## `publisher.py` — `EventPublisher(client, stream, maxlen=100000).publish(event)` → `XADD ... MAXLEN ~` → entry id.

## `rules.py` — `Rules.from_config(cfg)`
Per (camera, line): role + counts_toward_total. `decide(event)`:
wrong site → reject; unknown line → reject; OUT on entry_only / IN on exit_only → reject; else accept with `affects_total = counts_toward_total`.
(The camera already applies roles; the service checks again = one place decides.)

## `store.py` — `CountStore(client, site_id, timezone, keep_days)`
Keys per site per LOCAL day (Asia/Kolkata, midnight to midnight):
```
pc:site1:2026-11-30:totals   hash: in, out, inside, peak, peak_ts, underflow, last_event_ts
pc:site1:2026-11-30:lines    hash: "cam1:E1:in" -> 42, "cam1:E1:out" -> 40
pc:site1:2026-11-30:seen     set of counted event ids
```
- `apply(event, affects_total) -> ApplyResult(applied, inside, total_in, total_out, peak)` runs the Lua script (`register_script`).
- `get_counts(day=None) -> DayCounts`. `day_of(ts)`, `today()`.

## `update_counts.lua` — runs atomically inside Redis
KEYS = totals, lines, seen. ARGV = event_id, direction, "cam:line", affects_total "1"/"0", ts, ttl.
1. `SADD seen id` == 0 → duplicate → return the current numbers with applied = 0.
2. `HINCRBY lines cam:line:dir 1` (always, even if it does not affect the total).
3. If affects_total: IN → in+1, inside+1, new peak → `peak`, `peak_ts`. OUT → out+1; inside−1 if > 0, else `underflow`+1 (inside never < 0).
4. `last_event_ts`; `EXPIRE` all 3 keys (keep_days × 86400).
Returns `{applied, inside, in, out, peak}`.

## `consumer.py` — `Consumer(client, store, rules, stream, group, name, block_ms=2000, batch=100, claim_idle_ms=60000, on_result)`
- `ensure_group()` → `XGROUP CREATE ... id=0 MKSTREAM` (BUSYGROUP is ignored).
- `run_once()` order: 1) my own pending (`XREADGROUP ... "0"`, left over from a crash) → 2) `XAUTOCLAIM` events idle > 60 s from dead consumers → 3) new (`">"`, block 2 s).
- `handle()` = `_process` then **XACK only after** counting. Outcomes: counted / duplicate / rejected / bad / missing (entry trimmed). `stats` Counter.
- Crash before the ACK → the event is read again → the Lua script drops it as a duplicate.
- `run(stop)`: ConnectionError → retry with backoff 1 s → 30 s; NOGROUP → recreate the group.

## Tools
- `run_consumer.py` — `--name` (default `counter-<hostname>`; a 2nd instance in the same group shares the work). Prints today's totals, then one line per event:
  `10:15:32 COUNTED   cam1/E1 IN  | IN=5 OUT=2 INSIDE=3 PEAK=4`. Prints stats on Ctrl+C.
- `simulate_events.py` — `--count 20 --rate 2 --duplicates N`, uses the real cameras/lines from the config.

Status: Redis M0 ✅, service M1 ✅ (task 3 + 4). API / live page (task 5) not started.
