<script setup>
// Home: the room's three camera tiles, from one of two sources (the switch in the top bar, kept in the URL):
//   Live          phones / laptops used as cameras (/camera page). Each tile shows that camera's MJPEG stream
//                 (GET /api/live/<cam_id>/stream, boxes drawn by the backend) and the doorway tile lists the real
//                 per-face results from GET /api/live, polled every second. "+" on an idle tile opens /camera?cam=<id>.
//   Recorded      the demo recording (one take, "take" in data/video_config.json) played in sync, with its precomputed
//                 track boxes (/api/tracks) and event log. (This was the MultiCam page, /demo, which now redirects
//                 here: /?source=recorded.)
// The class roster is shown in both modes; the 2D room map (live tracking) only in Live. In Live, the event log, the
// map trails and the roster only run after Start (a session); before it they stay empty, and Stop freezes them.
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import {
  demoTakes, fetchDashboard, fetchDemoConfig, fetchLive, fetchTracks, fetchTrails, liveStreamUrl, removeLiveCamera,
  startLiveLog, stopLiveLog, liveFeatures,
} from '../api.js'
import { trackSave } from '../sessionSave.js'
import CameraCard from '../components/CameraCard.vue'
import ClassRoster from '../components/ClassRoster.vue'
import EventLog from '../components/EventLog.vue'
import RoomMap from '../components/RoomMap.vue'
import { useSyncedPlayback } from '../composables/useSyncedPlayback.js'
import { clockOf, eventsFromTracks } from '../takeEvents.js'
import { liveRoster, recordedRoster, resetLive, updateLive } from '../rosterStatus.js'

const ORDER = ['cam_1', 'cam_2', 'attendance_cam']
const POLL_MS = 1000

const route = useRoute()
const router = useRouter()
// Recorded mode offers the takes listed in data/video_config.json ("recorded"), each under its own name: take 1 as
// "Take 1" and take 3 as "Take 2". The other takes stay on the Drive (and in the config for the ML scripts).
// Internally the real take number is used (track files, videos); only the label is renamed.
const { take: defaultTake, recorded: recordedTakes } = demoTakes()
const takeFromUrl = () => (recordedTakes.some((t) => t.take === Number(route.query.take)) ? Number(route.query.take) : defaultTake)
const takeLabel = (n) => recordedTakes.find((t) => t.take === n)?.label ?? `Take ${n}`
const recorded = computed(() => route.query.source === 'recorded')
const selected = ref(takeFromUrl())

const dash = ref(null)       // course, roster, map and the live-mode event log (mock session until the DB has one)
const demo = ref(null)       // camera list (labels, places) and, in Recorded mode, the take's video URLs

// ---------------- source switch ----------------
function setSource(source, take = selected.value) {
  const query = source === 'recorded' ? { source, take: String(take) } : {}
  router.replace({ query })
}
watch(recorded, (on) => {
  if (on && started.value) stopSession()
  if (on) { startRecorded() } else { stop(); message.value = '' }
})

// ---------------- live ----------------
const live = ref(null)
const epoch = ref(Date.now())   // changes the stream URLs after the backend comes back, so the <img>s reconnect
let timer = null, wasOffline = false, alive = true

// ---------------- ATT features ----------------
// Which models the doorway camera runs. The backend keeps the choice; every poll re-reads it, so the ticks follow a
// backend restart or another host page. Face recognition is locked on; anti-spoofing can be turned off. Thresholds are the models' own.
const attFeatures = ref([])
let featureWrites = 0                       // a poll's answer that started before a click must not undo the click
async function refreshFeatures() {
  const seen = featureWrites
  const list = await liveFeatures()
  if (list && seen === featureWrites) attFeatures.value = list
}
async function setFeatures(keys) {
  featureWrites += 1
  attFeatures.value = attFeatures.value.map((f) => ({ ...f, on: f.locked || keys.includes(f.key) }))
  const list = await liveFeatures(keys)
  featureWrites += 1
  if (list) attFeatures.value = list
  else refreshFeatures()
}
const onKeys = () => attFeatures.value.filter((f) => f.on).map((f) => f.key)
const toggleFeature = (key) => setFeatures(onKeys().includes(key) ? onKeys().filter((k) => k !== key) : [...onKeys(), key])
const allOn = computed(() => attFeatures.value.every((f) => f.on))
const toggleAll = () => setFeatures(allOn.value ? [] : attFeatures.value.map((f) => f.key))

async function poll() {
  if (!recorded.value) refreshFeatures()
  const r = await fetchLive()
  if (!alive) return
  if (wasOffline && !r.offline) epoch.value = Date.now()
  wasOffline = r.offline
  live.value = r
  if (started.value && !recorded.value) {
    updateLive(r)
    record(r)
  }
  timer = setTimeout(poll, POLL_MS)
}

// ---------------- live session (Start / Stop) ----------------
// Before Start nothing is recorded: the log, the map and the roster are empty. Start resets them; each poll then adds
// events (connections, check-ins, spoofs, people appearing / leaving) and map points. Stop keeps what was recorded.
const started = ref(false)
const startedAt = ref(0)
const sessionEvents = ref([])     // newest first, EventLog shape { t, time, event, source }
const sessionTrails = ref({})     // "<cam>:<id>" -> { track_id, name, points: [[t, x, y]] }
const clock = ref(0)              // seconds since Start (map time)
const SPOOF_EVERY_MS = 5000, UNKNOWN_EVERY_MS = 10000, MAX_POINTS = 900
let seen = {}                     // what the previous poll showed, to report changes once

const hms = (ms) => new Date(ms).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' })
function logEvent(source, event, now = Date.now(), key = null) {
  sessionEvents.value = [{ t: (now - startedAt.value) / 1000, time: hms(now), event, source, key }, ...sessionEvents.value]
}

// ---------------- session log (CSV) ----------------
// "Save log" is on by default. At Stop (also when leaving the page or switching to Recorded) the session is written to
// logs/live_session_<start>_{faces,events,attendance}.csv and stored in the database (History). Untick it to keep nothing.
const saveLog = ref(true)
const logNote = ref(null)       // { ok, text } about the last session's log
let logStart = null             // Promise of the backend's session id
let logId = null                // the id once it has arrived (the tab-close handler cannot wait)

function logBody() {
  return {
    save: saveLog.value,
    events: [...sessionEvents.value].reverse().map(({ time, source, event }) => ({ time, source, event })),
    attendance: liveRoster(dash.value?.roster ?? []).filter((r) => r.status !== 'placeholder')
      .map(({ student_id, name, status, check_in, entry, exit, minutes, attended }) =>
        ({ student_id, name, status, check_in, entry, exit, minutes, attended })),
  }
}
async function finishLog() {
  const pending = logStart
  logStart = null
  logId = null
  if (!pending) return
  const body = logBody()        // taken now: a new Start resets the events while we wait
  const id = await pending
  if (!id) { logNote.value = { ok: false, text: 'Log not saved: the backend was not reachable at Start.' }; return }
  const r = await stopLiveLog({ ...body, id })
  if (!body.save) logNote.value = { ok: true, text: 'Log not saved (the "Save log" box was off).' }
  else if (!r.ok) logNote.value = { ok: false, text: `Log not saved. ${r.error}` }
  else if (!r.saved) logNote.value = { ok: false, text: 'Log not saved: the backend no longer had this session.' }
  else logNote.value = { ok: true, text: `Saved to History and ${r.files.join(', ')} (${r.face_rows} face rows).` }
}
// Closing or reloading the tab during a session: sendBeacon still reaches the backend.
function flushOnHide() {
  if (!started.value || !logId) return
  navigator.sendBeacon('/api/live/session/stop', new Blob([JSON.stringify({ ...logBody(), id: logId })], { type: 'application/json' }))
}

function startSession() {
  logNote.value = null
  logId = null
  const pending = startLiveLog()
  logStart = pending
  pending.then((id) => { if (logStart === pending) logId = id })
  resetLive()
  sessionEvents.value = []
  sessionTrails.value = {}
  seen = { connected: {}, doorSeq: {}, checkedIn: new Set(), inClass: new Set(), lastSpoof: {}, lastUnknown: 0 }
  startedAt.value = Date.now()
  clock.value = 0
  started.value = true
  logEvent('Hawkeye', 'Session started')
  if (live.value) record(live.value)
}
function stopSession() {
  started.value = false
  logEvent('Hawkeye', 'Session stopped')
  const saving = saveLog.value && logStart !== null
  const done = finishLog()
  if (saving) trackSave(done)                  // History shows a loading row meanwhile
}

function record(r) {
  const now = Date.now()
  clock.value = (now - startedAt.value) / 1000
  for (const c of r.cameras ?? []) {
    if (!!seen.connected[c.cam_id] !== c.connected) logEvent(c.cam_id, c.connected ? 'Camera connected' : 'Camera disconnected', now)
    seen.connected[c.cam_id] = c.connected
    if (!c.connected) continue
    // People on CAM 1 / CAM 2 are logged only when they cross the door (the backend reports each crossing once,
    // numbered); the map already shows everyone else.
    // A crossing is often logged before the doorway names the person (door handoff): its text then changes from
    // "ID 7 entered…" to "Le Mai Chi (ID 7) entered…", and the entry already in the log is updated in place.
    for (const d of c.door_events ?? []) {
      const key = `${c.cam_id}:${d.seq}`
      if (d.seq > (seen.doorSeq[c.cam_id] ?? 0)) {
        seen.doorSeq[c.cam_id] = d.seq
        if (d.t * 1000 >= startedAt.value) logEvent(c.cam_id, d.event, d.t * 1000, key)
      } else {
        const i = sessionEvents.value.findIndex((e) => e.key === key)
        if (i >= 0 && sessionEvents.value[i].event !== d.event) sessionEvents.value[i] = { ...sessionEvents.value[i], event: d.event }
      }
    }

    for (const f of c.faces ?? []) {
      if (f.live === false) {
        if (now - (seen.lastSpoof[c.cam_id] ?? 0) > SPOOF_EVERY_MS) logEvent(c.cam_id, 'Spoof detected', now)
        seen.lastSpoof[c.cam_id] = now
      } else if (f.name && c.cam_id === 'attendance_cam' && !seen.checkedIn.has(f.student_id)) {
        seen.checkedIn.add(f.student_id)
        logEvent(c.cam_id, `${f.name} checked in`, now)
      } else if (f.name && c.cam_id === 'cam_2' && !seen.inClass.has(f.student_id)) {
        seen.inClass.add(f.student_id)
        logEvent(c.cam_id, `${f.name} seen in class`, now)
      } else if (!f.name && c.cam_id === 'attendance_cam' && now - seen.lastUnknown > UNKNOWN_EVERY_MS) {
        seen.lastUnknown = now
        logEvent(c.cam_id, 'Unknown face at the door', now)
      }
    }

    for (const p of c.people ?? []) {
      if (!p.map) continue
      const key = `${c.cam_id}:${p.id}`
      const tr = (sessionTrails.value[key] ??= { track_id: key, name: null, points: [] })
      if (p.name) tr.name = p.name                     // named by the door handoff: the map merges both cameras' trails
      tr.points.push([clock.value, p.map[0], p.map[1]])
      if (tr.points.length > MAX_POINTS) tr.points.shift()
    }
  }
}
const liveOf = (camId) => live.value?.cameras.find((c) => c.cam_id === camId) ?? null
// Remove a live camera (also while its device is still sending), then refresh at once so the tile goes idle.
async function removeCam(camId) {
  try { await removeLiveCamera(camId) } catch (e) { console.warn(e) }
  await poll()
}
const streamOf = (camId) => (liveOf(camId)?.connected ? `${liveStreamUrl(camId)}?e=${epoch.value}` : undefined)
const connected = computed(() => live.value?.cameras.filter((c) => c.connected).length ?? 0)
// The doorway runs face recognition (locked), liveness and emotion (on by default); only it checks people in.
const facesOf = (camId) => liveOf(camId)?.faces ?? []
const peopleOf = (camId) => liveOf(camId)?.people ?? []
const handsOf = (camId) => liveOf(camId)?.hands ?? []

// ---------------- recorded (was MultiCam) ----------------
const tracks = ref({})
const takeTrails = ref([])     // room-map trails of the recorded take (GET /api/trails)
const message = ref('')
const cards = {}
const videoOf = (camId) => cards[camId]?.video
const cameras = computed(() => (demo.value ? ORDER.map((id) => demo.value.cameras.find((c) => c.cam_id === id)).filter(Boolean) : []))
const { srcs, playing, position, duration, seek, play, togglePause, restart, stop } = useSyncedPlayback(cameras, videoOf)

// Camera list + video URLs and the boxes for one take. Ignores answers for a take that is no longer selected.
function loadTake(n) {
  fetchDemoConfig(n).then((d) => { if (selected.value === n) demo.value = d })
  tracks.value = {}
  takeTrails.value = []
  fetchTrails(n).then((t) => { if (selected.value === n) takeTrails.value = t })
  Promise.all(ORDER.map((c) => fetchTracks(c, n))).then((list) => {
    if (selected.value === n) tracks.value = Object.fromEntries(ORDER.map((c, i) => [c, list[i]]))
  })
}
function startRecorded() {
  selected.value = takeFromUrl()
  loadTake(selected.value)
}
// Another take from the menu: stop the current one and load the new one (press Play to start it).
function choose(n) {
  if (n === selected.value && demo.value?.take === n) return
  stop()
  selected.value = n
  message.value = ''
  setSource('recorded', n)
  loadTake(n)
}

const streamable = computed(() => demo.value && !demo.value.offline && demo.value.take === selected.value
  && cameras.value.some((c) => c.available))
const takeTracks = (camId) => tracks.value[camId] ?? null
const hasVideo = computed(() => Object.keys(srcs.value).length > 0)

function playTake() {
  if (!streamable.value) {
    message.value = demo.value?.offline
      ? 'The backend is not running, so videos cannot stream. Start uvicorn.'
      : demo.value?.take !== selected.value
        ? `Loading ${takeLabel(selected.value)}…`
        : `No video found for ${takeLabel(selected.value)}. Check HAWKEYE_VIDEO_ROOT in backend/.env.`
    return
  }
  const ready = cameras.value.filter((c) => c.available)
  // No box while things work; only a warning when some videos are missing.
  message.value = ready.length < cameras.value.length ? `Only ${ready.length} of ${cameras.value.length} videos found.` : ''
  play(Object.fromEntries(ready.map((c) => [c.cam_id, c.url])))
}

// Event log that follows the video: the take's events up to the playback position.
const allTakeEvents = computed(() => eventsFromTracks(tracks.value,
  Object.fromEntries(cameras.value.map((c) => [c.cam_id, c.offset_s || 0]))))
const takeEvents = computed(() => (hasVideo.value ? allTakeEvents.value.filter((e) => e.t <= position.value + 0.05) : [])
  .map((e) => ({ ...e, time: clockOf(e.t) })))

// Roster status from the cameras, for the demo only (kept in the page, never saved to the database).
const roster = computed(() => {
  if (!recorded.value) { void live.value; return liveRoster(dash.value.roster) }   // re-evaluated on every poll
  return recordedRoster(dash.value.roster, tracks.value,
    Object.fromEntries(cameras.value.map((c) => [c.cam_id, c.offset_s || 0])), position.value, hasVideo.value)
})

// Map trails. Live: the session's trails (kept after Stop; empty before the first Start). Recorded: the take's trails
// (GET /api/trails), drawn up to the playback position; nothing before Play, and Restart / another take start empty.
const trails = computed(() => {
  if (!recorded.value) return started.value || sessionEvents.value.length ? Object.values(sessionTrails.value) : null
  if (!hasVideo.value) return takeTrails.value.map((tr) => ({ ...tr, points: [] }))
  return takeTrails.value.map((tr) => ({ ...tr, points: tr.points.filter((p) => p[0] <= position.value + 0.05) }))
})

// Playback line: drag to scrub. While dragging, the videos pause and resume on release.
let wasPlaying = false
function scrubStart() { wasPlaying = playing.value; if (wasPlaying) togglePause() }
function scrubEnd() { if (wasPlaying) togglePause() }
const fmtTime = (s) => (Number.isFinite(s) ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}` : '–:––')

// ---------------- page ----------------
onMounted(() => {
  fetchDashboard().then((d) => { dash.value = d })
  if (recorded.value) startRecorded()
  else fetchDemoConfig().then((d) => { if (!recorded.value) demo.value = d })
  window.addEventListener('pagehide', flushOnHide)
  poll()
})
onBeforeUnmount(() => {
  window.removeEventListener('pagehide', flushOnHide)
  if (started.value) stopSession()             // leaving the page ends the session, so its log is not lost
  alive = false
  clearTimeout(timer)
})

function faceText(f) {
  if (f.live === false) return 'Spoof detected'
  return f.name ? `Identity verified · ${f.name}${f.held ? ' (held)' : ''}` : 'Unknown face'
}
const capitalise = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s)
</script>

<template>
  <div v-if="!dash || !demo" class="loading">Loading Hawkeye…</div>
  <div v-else class="home">
    <!-- Same layout in both sources: source switch, the one main button, its extras, then the source's status. -->
    <!-- Three columns: title | the Live / Recorded switch, fixed in the middle | that source's controls on the right.
         The switch never moves when the source changes. -->
    <header class="topbar home-bar">
      <h1>{{ dash.course.id }} · Room {{ dash.course.room }}</h1>
      <div class="segmented" role="tablist" aria-label="Camera source">
        <button role="tab" :class="{ active: !recorded }" :aria-selected="!recorded" @click="setSource('live')">Live</button>
        <button role="tab" :class="{ active: recorded }" :aria-selected="recorded" @click="setSource('recorded')">Recorded</button>
      </div>
      <div class="demo-controls bar-right">
        <template v-if="recorded">
          <select class="input compact" aria-label="Recorded take" :value="selected" @change="choose(Number($event.target.value))">
            <option v-for="t in recordedTakes" :key="t.take" :value="t.take">{{ t.label }}</option>
          </select>
          <!-- One button: loads and plays the take the first time, then pauses / resumes it. -->
          <button class="btn" :disabled="!hasVideo" @click="restart">Restart</button>
          <button class="btn primary" @click="hasVideo ? togglePause() : playTake()">{{ playing ? '❚❚ Pause' : '▶ Play' }}</button>
        </template>
        <template v-else>
          <span class="muted">{{ connected }} of {{ live?.cameras.length ?? 3 }} cameras sending<template v-if="started"> · since {{ hms(startedAt) }}</template></span>
          <label class="muted save-log"><input type="checkbox" v-model="saveLog" /> Save log (CSV + History)</label>
          <button class="btn primary" @click="started ? stopSession() : startSession()">{{ started ? '■ Stop' : '▶ Start' }}</button>
        </template>
      </div>
    </header>

    <div v-if="recorded && message" class="notice"><span>{{ message }}</span></div>
    <p v-if="!recorded && logNote" class="muted small" :class="{ error: !logNote.ok }">{{ logNote.text }}</p>

    <div class="grid-top">
      <CameraCard v-for="cam in cameras" :key="cam.cam_id" :ref="(el) => { cards[cam.cam_id] = el }" :cam="cam"
        :live="!recorded" :stream="recorded ? undefined : streamOf(cam.cam_id)"
        :src="recorded ? srcs[cam.cam_id] : undefined" :tracks="recorded ? takeTracks(cam.cam_id) : null" :show-boxes="recorded"
        :highlight="cam.cam_id === 'attendance_cam'" @remove="removeCam">
        <template v-if="!recorded && liveOf(cam.cam_id)?.connected">
          <ul class="checks" :class="{ 'checks-scroll': cam.cam_id === 'attendance_cam' }">
            <li v-if="cam.cam_id !== 'attendance_cam'" class="ok">{{ peopleOf(cam.cam_id).length === 1 ? '1 person' : `${peopleOf(cam.cam_id).length} people` }} tracked
              <span class="muted">· {{ liveOf(cam.cam_id).fps }} fps</span></li>
            <li v-if="cam.cam_id === 'attendance_cam' && !facesOf(cam.cam_id).length" class="bad">No face in view</li>
            <!-- Identity, liveness and emotion lines only on the doorway camera; CAM 1 / CAM 2 show people tracked. -->
            <template v-for="(f, i) in (cam.cam_id === 'attendance_cam' ? facesOf(cam.cam_id) : [])" :key="i">
              <li :class="f.live !== false && f.name ? 'ok' : 'bad'">
                {{ faceText(f) }}<template v-if="f.live !== false && !f.name"> — <RouterLink to="/add">please register</RouterLink></template>
              </li>
              <li v-if="f.live != null" :class="f.live ? 'ok' : 'bad'">{{ f.live ? 'Liveness passed' : 'Spoof detected' }}</li>
              <li v-if="f.emotion" class="ok">Emotion: {{ capitalise(f.emotion) }}</li>
              <li v-if="'glasses' in f" class="muted">{{ f.glasses ? 'Glasses detected' : 'No glasses detected' }}</li>
              <li v-if="'mask' in f" class="muted">{{ f.mask ? 'Face mask detected' : 'No face mask detected' }}</li>
            </template>
            <template v-if="cam.cam_id === 'attendance_cam'">
              <li v-for="(h, i) in handsOf(cam.cam_id)" :key="'h' + i" class="muted">Gesture: {{ h.label }}</li>
            </template>
          </ul>
        </template>
      </CameraCard>
    </div>

    <!-- Collapsed until clicked. -->
    <details v-if="!recorded && attFeatures.length" class="card att-features">
      <summary class="att-head">
        <h2>ATT features</h2>
        <span class="muted small">{{ onKeys().length }} selected</span>
      </summary>
      <div class="att-grid">
        <label v-for="f in attFeatures" :key="f.key" class="att-option">
          <input type="checkbox" :checked="f.on" :disabled="f.locked" @change="toggleFeature(f.key)" />
          <strong>{{ f.label }}</strong>
        </label>
      </div>
      <button class="btn att-all" type="button" @click="toggleAll">{{ allOn ? 'Clear all' : 'Select all' }}</button>
    </details>

    <!-- Recorded: always shown (disabled before Play) so pressing Play does not change the page height. -->
    <div v-if="recorded" class="card timeline" :class="{ off: !hasVideo }">
      <button class="btn" :disabled="!hasVideo" :aria-label="playing ? 'Pause' : 'Play'" @click="togglePause">{{ playing ? '❚❚' : '▶' }}</button>
      <span class="mono">{{ fmtTime(position) }}</span>
      <input type="range" :disabled="!hasVideo" min="0" :max="duration || 0" step="0.05" :value="position" aria-label="Playback position"
        @pointerdown="scrubStart" @pointerup="scrubEnd" @input="seek(Number($event.target.value))" />
      <span class="mono muted">{{ fmtTime(duration) }}</span>
    </div>

    <!-- Recorded: the take's event log under the playback line. Live: event log and 2D tracking map side by side. -->
    <!-- Event log and 2D room map side by side, in both sources. -->
    <div class="grid-log-map">
      <EventLog v-if="recorded" class="demo-log" :events="takeEvents" :title="`Event log · ${takeLabel(selected)}`" />
      <!-- Live: the session's events, recorded from the cameras between Start and Stop (empty before Start). -->
      <EventLog v-else :events="sessionEvents" :title="started ? 'Event log · live' : 'Event log'" />
      <RoomMap :map="dash.map" :room="dash.course.room" :trails="trails"
        :time="recorded ? (hasVideo ? position : undefined) : clock" />
    </div>

    <ClassRoster :roster="roster" />
  </div>
</template>

<style scoped>
.att-features { padding: var(--space-3) var(--space-4); margin-bottom: var(--space-5); }
.att-head { display: flex; align-items: center; gap: 12px; cursor: pointer; list-style: none; user-select: none; }
.att-head::-webkit-details-marker { display: none; }
.att-head::after { content: '▸'; margin-left: auto; color: var(--muted); }
.att-features[open] .att-head::after { content: '▾'; }
.att-head h2 { margin: 0; }
.att-all { margin-top: 12px; }
.att-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 10px 20px; margin-top: 10px; }
.att-option { display: flex; align-items: center; gap: 8px; cursor: pointer; }
.att-option input:disabled { cursor: not-allowed; }
/* Doorway results: several faces (and hands) would make the card grow; cap it at about five lines and scroll. */
.checks-scroll { max-height: 130px; overflow-y: auto; overscroll-behavior: contain; align-content: start; }
.save-log { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
.home-bar { display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 16px; }
.home-bar h1 { justify-self: start; white-space: nowrap; }
.bar-right { justify-self: end; justify-content: flex-end; }
/* Segmented switch: grey track, the chosen source in the app's pink accent. */
.segmented { display: inline-flex; background: #ecebe8; border-radius: 10px; padding: 3px; gap: 2px; }
.segmented button { border: 0; background: transparent; color: var(--muted); font: inherit; font-size: 14px; font-weight: 500;
  padding: 6px 18px; border-radius: 8px; cursor: pointer; transition: background .15s, color .15s; }
.segmented button:hover { color: var(--text); }
.segmented button.active { background: linear-gradient(90deg, var(--accent), var(--accent-strong)); color: #2b2b2b; font-weight: 600;
  box-shadow: 0 1px 2px rgba(0, 0, 0, .12); }
@media (max-width: 820px) {
  .home-bar { grid-template-columns: 1fr; justify-items: start; }
  .bar-right { justify-self: start; }
}
</style>
