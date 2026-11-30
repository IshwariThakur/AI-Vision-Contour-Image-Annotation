// Interaction logger for the effort study.
// - Every event has a client uid; the server ignores duplicates, so uploads can
//   be retried safely.
// - The queue is kept in localStorage until the server acknowledges it, so a
//   failed upload or a closed tab does not silently lose records.
// - Tab visibility changes are logged, so breaks are not counted as work.

import { api, makeUid } from './api.js'
import { getMode, getTrial } from './trial.js'

const STORE = 'deepsea.eventQueue.v2'
const MAX_QUEUE = 20000
const sessionId = makeUid('s')
const listeners = new Set()
let context = { imageId: null }
let failures = 0
let nextAttempt = 0
let lastError = null
let flushing = false

function load() {
  try { return JSON.parse(localStorage.getItem(STORE)) || [] } catch { return [] }
}
let queue = load()

function persist() {
  try { localStorage.setItem(STORE, JSON.stringify(queue.slice(-MAX_QUEUE))) } catch { /* full or unavailable */ }
  const st = status()
  listeners.forEach((fn) => fn(st))
}

export function status() {
  return { pending: queue.length, lastError, failures }
}

export function subscribeLog(fn) {
  listeners.add(fn)
  fn(status())
  return () => listeners.delete(fn)
}

export function setLogContext(ctx) {
  context = { ...context, ...ctx }
}

export function logEvent(kind, { imageId, annotationUid = null, suggestionUid = null, payload = null } = {}) {
  const t = getTrial()
  queue.push({
    uid: makeUid('e'),
    kind,
    ts: Date.now() / 1000,
    session_id: sessionId,
    trial_uid: t?.uid ?? null,
    participant: t?.participant ?? null,
    mode: getMode(),
    image_id: imageId === undefined ? context.imageId : imageId,
    annotation_uid: annotationUid,
    suggestion_uid: suggestionUid,
    payload,
  })
  persist()
  if (queue.length >= 50) flush()
}

export async function flush({ force = false } = {}) {
  if (flushing || !queue.length) return
  if (!force && Date.now() < nextAttempt) return
  flushing = true
  const batch = queue.slice(0, 500)
  try {
    const res = await api.postEvents(batch)
    const acked = new Set(res.acked)
    queue = queue.filter((e) => !acked.has(e.uid))
    failures = 0
    lastError = null
  } catch (e) {
    failures += 1
    lastError = e.message
    nextAttempt = Date.now() + Math.min(60000, 1000 * 2 ** failures)
  } finally {
    flushing = false
    persist()
  }
}

setInterval(flush, 3000)

document.addEventListener('visibilitychange', () => {
  logEvent(document.visibilityState === 'hidden' ? 'visibility_hidden' : 'visibility_visible')
  if (document.visibilityState === 'hidden' && queue.length && navigator.sendBeacon) {
    // best effort; the queue stays in storage until a normal upload is acknowledged
    navigator.sendBeacon('api/events', new Blob([JSON.stringify({ events: queue.slice(0, 500) })],
      { type: 'application/json' }))
  }
})
