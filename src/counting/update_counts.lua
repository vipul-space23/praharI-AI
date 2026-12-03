-- Apply ONE crossing event to the daily counts. Runs atomically inside Redis:
-- no other command can run between the steps, so counts are never half-updated.
--
-- KEYS[1]  daily totals hash   pc:{site}:{day}:totals
-- KEYS[2]  daily per-line hash pc:{site}:{day}:lines
-- KEYS[3]  seen event ids set  pc:{site}:{day}:seen
--
-- ARGV[1]  event_id
-- ARGV[2]  direction           "in" | "out"
-- ARGV[3]  line field prefix   "{camera}:{line}"
-- ARGV[4]  affects_total       "1" | "0"
-- ARGV[5]  event ts            unix seconds (string)
-- ARGV[6]  ttl seconds         how long the day's keys are kept
--
-- Returns {applied, inside, in, out, peak}
--   applied = 1 new event counted, 0 duplicate (already counted, nothing changed)

local totals, lines, seen = KEYS[1], KEYS[2], KEYS[3]
local event_id, direction, prefix = ARGV[1], ARGV[2], ARGV[3]
local affects_total, ts, ttl = ARGV[4], ARGV[5], tonumber(ARGV[6])

local function snapshot(applied)
  local v = redis.call('HMGET', totals, 'inside', 'in', 'out', 'peak')
  return {applied, tonumber(v[1]) or 0, tonumber(v[2]) or 0, tonumber(v[3]) or 0, tonumber(v[4]) or 0}
end

-- 1. Dedupe: SADD returns 0 when the id is already in the set
if redis.call('SADD', seen, event_id) == 0 then
  return snapshot(0)
end

-- 2. Per-line counter (always, so every door can be audited)
redis.call('HINCRBY', lines, prefix .. ':' .. direction, 1)

-- 3. Site totals
if affects_total == '1' then
  if direction == 'in' then
    redis.call('HINCRBY', totals, 'in', 1)
    local inside = redis.call('HINCRBY', totals, 'inside', 1)
    local peak = tonumber(redis.call('HGET', totals, 'peak')) or 0
    if inside > peak then
      redis.call('HSET', totals, 'peak', inside, 'peak_ts', ts)
    end
  else
    redis.call('HINCRBY', totals, 'out', 1)
    local inside = tonumber(redis.call('HGET', totals, 'inside')) or 0
    if inside > 0 then
      redis.call('HINCRBY', totals, 'inside', -1)
    else
      -- more exits than entries: keep inside at 0, but remember it happened
      redis.call('HINCRBY', totals, 'underflow', 1)
    end
  end
end

redis.call('HSET', totals, 'last_event_ts', ts)

-- 4. Old days clean themselves up
redis.call('EXPIRE', totals, ttl)
redis.call('EXPIRE', lines, ttl)
redis.call('EXPIRE', seen, ttl)

return snapshot(1)
