// Study trial state. A trial = one participant doing a measured task in ONE
// fixed mode (manual or assisted). The mode cannot change during a trial:
// ending the trial and starting a new one creates a clearly separate record.
// Without a trial the app runs in "free" mode (all tools, not part of the study).

import { api, makeUid } from './api.js'

const KEY = 'deepsea.trial.v2'
const listeners = new Set()

function read() {
  try { return JSON.parse(localStorage.getItem(KEY)) } catch { return null }
}

let current = read()

function write(t) {
  current = t
  try {
    if (t) localStorage.setItem(KEY, JSON.stringify(t))
    else localStorage.removeItem(KEY)
  } catch { /* storage unavailable: state lives in memory only */ }
  listeners.forEach((fn) => fn(current))
}

export const getTrial = () => current
export const getMode = () => current?.mode ?? 'free'

export function subscribeTrial(fn) {
  listeners.add(fn)
  return () => listeners.delete(fn)
}

export async function startTrial({ projectId, participant, mode, note }) {
  const uid = makeUid('t')
  const t = await api.createTrial({ uid, project_id: projectId, participant, mode, note })
  write({ uid, id: t.id, projectId, participant, mode, startedAt: Date.now(), paused: false })
  return current
}

export async function endTrial() {
  if (!current) return
  try { await api.endTrial(current.uid) } finally { write(null) }
}

export function setPaused(paused) {
  if (current) write({ ...current, paused })
}

// First time this image is opened in the running trial? (remembered per trial)
export function firstVisitInTrial(imageId) {
  if (!current) return false
  const key = `deepsea.trial.visits.${current.uid}`
  let seen = []
  try { seen = JSON.parse(localStorage.getItem(key)) || [] } catch { /* storage unavailable */ }
  if (seen.includes(imageId)) return false
  try { localStorage.setItem(key, JSON.stringify([...seen, imageId])) } catch { /* ignore */ }
  return true
}
