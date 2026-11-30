// Thin wrapper around the backend REST API.

export class ApiError extends Error {
  constructor(message, status, body) {
    super(message)
    this.status = status
    this.body = body
  }
}

async function handle(res) {
  if (!res.ok) {
    let body = null
    let msg = res.statusText
    try {
      body = await res.json()
      msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch { /* not json */ }
    throw new ApiError(msg, res.status, body)
  }
  return res.status === 204 ? null : res.json()
}

const json = (method, body, extra = {}) => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
  ...extra,
})

export const api = {
  listProjects: () => fetch('api/projects').then(handle),
  createProject: (name, classes) => fetch('api/projects', json('POST', { name, classes })).then(handle),
  getProject: (pid) => fetch(`api/projects/${pid}`).then(handle),
  deleteProject: (pid) => fetch(`api/projects/${pid}`, { method: 'DELETE' }).then(handle),
  addClass: (pid, name) => fetch(`api/projects/${pid}/classes`, json('POST', { name })).then(handle),
  deleteImage: (iid) => fetch(`api/images/${iid}`, { method: 'DELETE' }).then(handle),
  setCovers: (pid, imageIds) => fetch(`api/projects/${pid}/covers`, json('PUT', { image_ids: imageIds })).then(handle),
  renameClass: (cid, name) => fetch(`api/classes/${cid}`, json('PATCH', { name })).then(handle),
  deleteClass: (cid, reassignTo = null) =>
    fetch(`api/classes/${cid}${reassignTo ? `?reassign_to=${reassignTo}` : ''}`, { method: 'DELETE' }).then(handle),

  listImages: (pid) => fetch(`api/projects/${pid}/images`).then(handle),
  uploadImages: (pid, files) => {
    const fd = new FormData()
    files.forEach((f) => fd.append('files', f))
    return fetch(`api/projects/${pid}/images`, { method: 'POST', body: fd }).then(handle)
  },
  getImage: (iid) => fetch(`api/images/${iid}`).then(handle),
  setStatus: (iid, status, emptyConfirmed = false) =>
    fetch(`api/images/${iid}/status`, json('PUT', { status, empty_confirmed: emptyConfirmed })).then(handle),
  setTags: (iid, classIds) => fetch(`api/images/${iid}/tags`, json('PUT', { class_ids: classIds })).then(handle),

  getAnnotations: (iid) => fetch(`api/images/${iid}/annotations`).then(handle),
  putAnnotations: (iid, annotations, opts = {}) =>
    fetch(`api/images/${iid}/annotations`, json('PUT', { annotations }, opts)).then(handle),

  modelStatus: () => fetch('api/model').then(handle),
  modelLoad: () => fetch('api/model/load', { method: 'POST' }).then(handle),
  samPrepare: (iid, variant) => fetch(`api/images/${iid}/sam/prepare?variant=${variant}`, { method: 'POST' }).then(handle),
  sam: (iid, body) => fetch(`api/images/${iid}/sam`, json('POST', body)).then(handle),
  detectorStatus: () => fetch('api/detector').then(handle),
  detect: (iid, body) => fetch(`api/images/${iid}/detect`, json('POST', body)).then(handle),
  detections: (iid) => fetch(`api/images/${iid}/detections`).then(handle),
  rejectDetection: (uid) => fetch(`api/detections/${uid}/decision`, json('POST', { decision: 'rejected' })).then(handle),
  decide: (suid, decision, annotationUid = null) =>
    fetch(`api/suggestions/${suid}/decision`, json('POST', { decision, annotation_uid: annotationUid })).then(handle),
  maskToPolygon: (rle, simplify = 1.0) =>
    fetch('api/geometry/mask-to-polygon', json('POST', { rle, simplify })).then(handle),

  createTrial: (body) => fetch('api/trials', json('POST', body)).then(handle),
  endTrial: (uid) => fetch(`api/trials/${uid}/end`, { method: 'POST' }).then(handle),
  postEvents: (events) => fetch('api/events', json('POST', { events })).then(handle),

  imageUrl: (iid, enhanced = false) => `api/images/${iid}/file${enhanced ? '?enhanced=true' : ''}`,
  thumbUrl: (iid) => `api/images/${iid}/thumb`,
  exportUrl: (pid, format, onlyDone, skips = {}) =>
    `api/projects/${pid}/export?format=${format}&only_done=${onlyDone}` +
    `&box_only=${skips.box_only || 'ask'}&unconvertible=${skips.unconvertible || 'ask'}`,
}

export function makeUid(prefix = 'u') {
  try {
    if (window.crypto?.randomUUID) return prefix + window.crypto.randomUUID().replace(/-/g, '')
  } catch { /* insecure context (plain http on a remote host) */ }
  const rnd = new Uint8Array(16)
  window.crypto.getRandomValues(rnd)
  return prefix + Array.from(rnd, (b) => b.toString(16).padStart(2, '0')).join('')
}
