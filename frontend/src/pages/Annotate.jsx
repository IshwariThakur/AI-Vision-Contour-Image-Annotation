import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, makeUid } from '../api.js'
import { flush, logEvent, setLogContext } from '../logger.js'
import { linkProps, navigate, setNavigationGuard } from '../nav.js'
import { useTrial } from '../hooks.js'
import { firstVisitInTrial } from '../trial.js'
import AnnotationCanvas from '../components/AnnotationCanvas.jsx'

function withBBox(a) {
  if (a.kind !== 'polygon') return a
  const xs = a.polygon.map((p) => p[0]), ys = a.polygon.map((p) => p[1])
  const x = Math.min(...xs), y = Math.min(...ys)
  return { ...a, x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y }
}

const toLocal = (a) => ({ ...a, key: a.uid })
const toPayload = (a) => ({
  uid: a.uid, class_id: a.class_id, kind: a.kind, x: a.x, y: a.y, w: a.w, h: a.h,
  polygon: a.kind === 'polygon' ? a.polygon : null, rle: a.kind === 'mask' ? a.rle : null,
  origin: a.origin, suggestion_uid: a.suggestion_uid || null, edited: !!a.edited, derived_from: a.derived_from || null,
})
const EMPTY_SAM = { points: [], labels: [], box: null, suggestion: null, waiting: false, detectionUid: null }
const EMPTY_DET = { present: null, info: null, list: [], waiting: false, error: null, last: null }

export default function Annotate({ imageId }) {
  const trial = useTrial()
  const mode = trial?.mode ?? 'free'
  const assistAllowed = mode !== 'manual'

  const [image, setImage] = useState(null)
  const [project, setProject] = useState(null)
  const [anns, setAnns] = useState([])
  const [tags, setTags] = useState([])
  const [selectedKey, setSelectedKey] = useState(null)
  // AI segment is the default tool wherever AI is allowed (free labelling, assisted trials)
  const [tool, setTool] = useState(assistAllowed ? 'sam' : 'box')
  const [activeClassId, setActiveClassId] = useState(null)
  const [enhanced, setEnhanced] = useState(false)
  const [showLabels, setShowLabels] = useState(false)   // all label tags; the selected one is always shown
  const [maskOpacity, setMaskOpacity] = useState(0.18)
  const [zoom, setZoom] = useState(1)
  const [zoomSignal, setZoomSignal] = useState(null)
  const [showKeys, setShowKeys] = useState(false)
  const [panelOpen, setPanelOpen] = useState(true)
  const [panning, setPanning] = useState(false)
  const [fitSignal, setFitSignal] = useState(0)
  const [saveState, setSaveState] = useState('saved')
  const [saveError, setSaveError] = useState('')
  const [finalizing, setFinalizing] = useState(false)
  const [flash, setFlash] = useState('')
  const [error, setError] = useState('')
  const [model, setModel] = useState({ state: 'unknown', info: null })
  const [sam, setSam] = useState(EMPTY_SAM)

  const annsRef = useRef([])
  const samRef = useRef(EMPTY_SAM)
  const versionRef = useRef(0)
  const savedVersionRef = useRef(0)
  const saveInFlight = useRef(null)
  const history = useRef([])
  const finalizingRef = useRef(false)
  const completedRef = useRef(false)
  const openedAt = useRef(Date.now())

  const log = useCallback((kind, opts = {}) => logEvent(kind, { imageId, ...opts }), [imageId])
  const showFlash = (msg) => { setFlash(msg); setTimeout(() => setFlash(''), 3000) }
  const updateSam = (next) => { samRef.current = next; setSam(next) }
  // open-vocabulary detector (Grounding DINO): boxes for the project's own labels
  const [det, setDet] = useState(EMPTY_DET)
  const detRef = useRef(EMPTY_DET)
  const updateDet = (patch) => { detRef.current = { ...detRef.current, ...patch }; setDet(detRef.current) }
  const [detThreshold, setDetThreshold] = useState(0.30)
  const [detOnlyActive, setDetOnlyActive] = useState(false)
  const dirty = () => versionRef.current !== savedVersionRef.current
  const imageRef = useRef(null)
  const [reopened, setReopened] = useState(false)
  const [preLabelled, setPreLabelled] = useState(0)
  // The server reopens a finished image when its saved labels change.
  const applyStatus = (status) => {
    const prev = imageRef.current
    if (!prev || prev.status === status) return
    imageRef.current = { ...prev, status }
    setImage(imageRef.current)
    if (prev.status === 'done' && status !== 'done') {
      setReopened(true)
      log('image_reopened', { payload: { status } })
    }
  }
  const refreshStatus = async () => {
    try { applyStatus((await api.getImage(imageId)).status) } catch { /* shown on next load */ }
  }

  // ---------------------------------------------------------------- loading
  useEffect(() => {
    let alive = true
    setLogContext({ imageId })
    ;(async () => {
      try {
        const im = await api.getImage(imageId)
        const [p, list] = await Promise.all([api.getProject(im.project_id), api.getAnnotations(imageId)])
        if (!alive) return
        imageRef.current = im
        setReopened(false)
        setImage(im)
        setProject(p)
        setTags(im.tags || [])
        const local = list.map(toLocal)
        annsRef.current = local
        setAnns(local)
        setActiveClassId(p.classes[0]?.id ?? null)
        openedAt.current = Date.now()
        log('task_start', { payload: { n_existing: local.length, status: im.status, mode } })
        const first = firstVisitInTrial(imageId)
        setPreLabelled(first && local.length > 0 ? local.length : 0)
        if (first && local.length > 0) log('prelabelled_warning', { payload: { n_existing: local.length } })
      } catch (e) { setError(e.message) }
    })()
    return () => {
      alive = false
      setLogContext({ imageId: null })
      // safety net for exits that bypass the guard (browser back button)
      if (dirty()) {
        api.putAnnotations(imageId, annsRef.current.map(toPayload), { keepalive: true }).catch(() => {})
        logEvent('save', { imageId, payload: { via: 'unmount_keepalive' } })
      }
      if (samRef.current.suggestion) {
        api.decide(samRef.current.suggestion.uid, 'rejected').catch(() => {})
        logEvent('suggestion_reject', { imageId, suggestionUid: samRef.current.suggestion.uid, payload: { reason: 'left_image' } })
      }
      if (!completedRef.current) {
        logEvent('task_leave', { imageId, payload: { seconds: (Date.now() - openedAt.current) / 1000, n_annotations: annsRef.current.length } })
      }
      flush()
    }
  }, [imageId])

  // model status (assisted / free only)
  useEffect(() => {
    if (!assistAllowed) { setModel({ state: 'off', info: null }); return }
    let alive = true
    ;(async () => {
      try {
        const st = await api.modelStatus()
        if (!alive) return
        if (st.loaded) { setModel({ state: 'ready', info: st }); return }
        if (!st.checkpoint_present) { setModel({ state: 'unavailable', info: st }); return }
        setModel({ state: 'loading', info: st })
        const t0 = performance.now()
        const loaded = await api.modelLoad()
        log('model_load', { payload: { client_ms: Math.round(performance.now() - t0), device: loaded.device } })
        if (alive) setModel({ state: 'ready', info: loaded })
      } catch (e) {
        if (alive) setModel({ state: 'unavailable', info: { error: e.message } })
      }
    })()
    return () => { alive = false }
  }, [assistAllowed])

  useEffect(() => {
    if (!assistAllowed) { updateDet({ ...EMPTY_DET, present: false }); return }
    let alive = true
    api.detectorStatus()
      .then((st) => alive && updateDet({ present: !!st.present, info: st }))
      .catch((e) => alive && updateDet({ present: false, info: { error: e.message } }))
    return () => { alive = false }
  }, [assistAllowed])

  useEffect(() => {
    updateDet({ list: [], error: null, last: null, waiting: false })
    if (!assistAllowed) return
    let alive = true
    api.detections(imageId).then((list) => alive && updateDet({ list })).catch(() => {})
    return () => { alive = false }
  }, [imageId, assistAllowed])

  useEffect(() => { if (!assistAllowed && tool === 'sam') setTool('box') }, [assistAllowed])
  // no model (e.g. weights missing): fall back to manual drawing instead of a dead tool
  useEffect(() => { if (model.state === 'unavailable' && tool === 'sam') setTool('box') }, [model.state])

  // Warm-up: encode the image as soon as it is open, so the first click is fast.
  // Not counted as waiting time; if the user clicks before it is finished, the
  // click waits for it and that wait IS included in the click's response time.
  useEffect(() => {
    if (!assistAllowed || model.state !== 'ready') return
    const variant = enhanced ? 'enhanced' : 'raw'
    const t0 = performance.now()
    api.samPrepare(imageId, variant)
      .then((r) => log('model_prepare', { payload: { variant, client_ms: Math.round(performance.now() - t0),
                                                     embed_ms: r.embed_ms, cached: r.cached } }))
      .catch(() => { /* the first click will encode instead */ })
  }, [imageId, enhanced, model.state, assistAllowed])

  const classById = useMemo(() => Object.fromEntries((project?.classes || []).map((c) => [c.id, c])), [project])

  // ---------------------------------------------------------------- annotation state
  const pushHistory = () => {
    history.current.push(annsRef.current)
    if (history.current.length > 100) history.current.shift()
  }
  const apply = (next, { record = true } = {}) => {
    if (record) pushHistory()
    annsRef.current = next
    versionRef.current += 1
    setAnns(next)
    setSaveState('unsaved')
  }
  const markEdited = (a) => (a.origin === 'sam' ? { ...a, edited: true } : a)

  const onCreate = (geom) => {
    if (!activeClassId) { showFlash('Add a label on the project page first'); return }
    const uid = makeUid('a')
    const a = withBBox({ uid, key: uid, class_id: activeClassId, origin: 'manual', edited: false, ...geom })
    apply([...annsRef.current, a])
    setSelectedKey(a.key)
    log('ann_create', { annotationUid: uid, payload: { kind: a.kind, origin: 'manual', class: classById[activeClassId]?.name } })
  }
  const onChange = (key, patch) => {
    apply(annsRef.current.map((a) => (a.key === key ? markEdited(withBBox({ ...a, ...patch })) : a)), { record: false })
  }
  const onEditStart = () => pushHistory()
  const onEditEnd = (key, what) => {
    const a = annsRef.current.find((x) => x.key === key)
    log('ann_edit', { annotationUid: key, suggestionUid: a?.suggestion_uid, payload: { what, kind: a?.kind, origin: a?.origin } })
  }
  const deleteSelected = () => {
    const a = annsRef.current.find((x) => x.key === selectedKey)
    if (!a) return
    apply(annsRef.current.filter((x) => x.key !== selectedKey))
    setSelectedKey(null)
    log('ann_delete', { annotationUid: a.uid, suggestionUid: a.suggestion_uid, payload: { kind: a.kind, origin: a.origin } })
  }
  const changeClass = (key, classId) => {
    const a = annsRef.current.find((x) => x.key === key)
    if (!a || a.class_id === classId) return
    apply(annsRef.current.map((x) => (x.key === key ? markEdited({ ...x, class_id: classId }) : x)))
    log('ann_edit', { annotationUid: key, suggestionUid: a.suggestion_uid, payload: { what: 'class', origin: a.origin } })
  }
  const undo = () => {
    const prev = history.current.pop()
    if (!prev) return
    annsRef.current = prev
    versionRef.current += 1
    setAnns(prev)
    setSaveState('unsaved')
    log('undo')
  }

  // ---------------------------------------------------------------- saving
  const save = async () => {
    if (saveInFlight.current) await saveInFlight.current
    if (!dirty()) { setSaveState('saved'); return true }
    const version = versionRef.current
    const payload = annsRef.current.map(toPayload)
    setSaveState('saving')
    const p = api.putAnnotations(imageId, payload)
      .then(async () => {
        savedVersionRef.current = version
        setSaveState(dirty() ? 'unsaved' : 'saved')
        setSaveError('')
        log('save', { payload: { n_annotations: payload.length } })
        if (imageRef.current?.status === 'done') await refreshStatus()
        return true
      })
      .catch((e) => {
        setSaveState('failed')
        setSaveError(e.message)
        log('save_failed', { payload: { message: e.message } })
        return false
      })
      .finally(() => { saveInFlight.current = null })
    saveInFlight.current = p
    return p
  }
  const saveUntilClean = async () => {
    for (let i = 0; i < 3; i++) {
      if (!(await save())) return false
      if (!dirty()) return true
    }
    return !dirty()
  }

  useEffect(() => setNavigationGuard(async () => {
    if (finalizingRef.current) return false
    if (samRef.current.waiting || detRef.current.waiting) {
      showFlash('Waiting for the model – try again in a moment'); return false
    }
    const ok = await saveUntilClean()
    if (!ok) showFlash('Could not save – staying on this image')
    return ok
  }), [imageId])

  useEffect(() => {
    const warn = (e) => { if (dirty()) { e.preventDefault(); e.returnValue = '' } }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [])

  const goto = (id) => navigate(id ? `#/annotate/${id}` : `#/project/${image.project_id}`)

  const markDone = async () => {
    if (finalizingRef.current) return
    if (samRef.current.suggestion || samRef.current.waiting) {
      showFlash('Accept or reject the AI suggestion first'); return
    }
    finalizingRef.current = true
    setFinalizing(true)
    try {
      if (!(await saveUntilClean())) { showFlash('Save failed – the image was not marked reviewed'); return }
      let empty = false
      if (annsRef.current.length === 0) {
        empty = window.confirm('No objects are labelled. Confirm that this image contains none of the project labels?')
        if (!empty) return
      }
      await api.setStatus(imageId, 'done', empty)
      completedRef.current = true
      log('task_complete', { payload: { n_annotations: annsRef.current.length, empty_confirmed: empty,
                                        seconds: (Date.now() - openedAt.current) / 1000 } })
      flush({ force: true })
      window.location.hash = image.next_id ? `#/annotate/${image.next_id}` : `#/project/${image.project_id}`
    } catch (e) {
      setError(`Could not mark done: ${e.message}`)
    } finally {
      finalizingRef.current = false
      setFinalizing(false)
    }
  }

  // ---------------------------------------------------------------- SAM
  const rejectSuggestion = async (reason = 'user') => {
    const s = samRef.current.suggestion
    const fromBox = samRef.current.detectionUid
    updateSam(EMPTY_SAM)
    if (fromBox) {
      updateDet({ list: detRef.current.list.filter((d) => d.uid !== fromBox) })
      if (!s) { try { await api.rejectDetection(fromBox) } catch { /* already decided */ } }
      log('detection_reject', { payload: { detection_uid: fromBox, via: 'outline', reason } })
    }
    if (!s) return
    log('suggestion_reject', { suggestionUid: s.uid, payload: { reason } })
    try { await api.decide(s.uid, 'rejected') } catch { /* already decided */ }
  }

  const requestSam = async (update) => {
    if (!assistAllowed) return
    const cur = samRef.current
    if (cur.waiting) { showFlash('Still waiting for the model'); return }
    if (model.state === 'unavailable') { showFlash('The model is not available (see the AI panel)'); return }
    const next = { ...cur, error: null }
    if (update.box) next.box = update.box
    if (update.point) { next.points = [...cur.points, update.point]; next.labels = [...cur.labels, update.label] }
    if (update.detectionUid) next.detectionUid = update.detectionUid
    const parent = cur.suggestion?.uid || null
    updateSam({ ...next, waiting: true })
    const variant = enhanced ? 'enhanced' : 'raw'
    log('sam_request', { suggestionUid: parent, payload: { n_points: next.points.length, has_box: !!next.box,
                                                           variant, refine: !!parent } })
    const t0 = performance.now()
    try {
      const res = await api.sam(imageId, { points: next.points, labels: next.labels, box: next.box,
                                           variant, parent_uid: parent, trial_uid: trial?.uid ?? null,
                                           detection_uid: next.detectionUid ?? null })
      const clientMs = Math.round(performance.now() - t0)
      log('sam_response', { suggestionUid: res.uid, payload: { client_ms: clientMs, embed_ms: res.embed_ms,
                                                               infer_ms: res.infer_ms, cached: res.cached,
                                                               score: res.score, area: res.area } })
      updateSam({ ...next, waiting: false, suggestion: { ...res, clientMs } })
      if (model.state !== 'ready') setModel((m) => ({ ...m, state: 'ready' }))
      if (!res.area) showFlash('The model found no object here – add a point or reject')
    } catch (e) {
      const clientMs = Math.round(performance.now() - t0)
      log('sam_error', { suggestionUid: parent, payload: { client_ms: clientMs, message: e.message, status: e.status } })
      updateSam({ ...next, suggestion: cur.suggestion, waiting: false, error: e.message })
      if (e.status === 503) setModel({ state: 'unavailable', info: { error: e.message } })
    }
  }

  const acceptSuggestion = async () => {
    const s = samRef.current.suggestion
    if (!s) return
    if (!s.area) { showFlash('Empty suggestion – reject it or add points'); return }
    if (!activeClassId) { showFlash('Pick a label first'); return }
    const uid = makeUid('a')
    const [x, y, w, h] = s.bbox
    const a = { uid, key: uid, class_id: activeClassId, kind: 'mask', rle: s.rle, contours: s.contours,
                x, y, w, h, origin: 'sam', suggestion_uid: s.uid, edited: false }
    apply([...annsRef.current, a])
    const fromBox = samRef.current.detectionUid
    updateSam(EMPTY_SAM)
    if (fromBox) updateDet({ list: detRef.current.list.filter((d) => d.uid !== fromBox) })
    log('suggestion_accept', { suggestionUid: s.uid, annotationUid: uid,
                               payload: { class: classById[activeClassId]?.name, score: s.score,
                                          detection_uid: fromBox || undefined } })
    log('ann_create', { annotationUid: uid, suggestionUid: s.uid, payload: { kind: 'mask', origin: 'sam' } })
    try { await api.decide(s.uid, 'accepted', uid) } catch (e) { showFlash(`Decision not recorded: ${e.message}`) }
  }

  const findObjects = async () => {
    if (!assistAllowed || detRef.current.waiting || !project.classes.length) return
    if (detRef.current.present === false) { showFlash('The object finder is not installed (see the AI panel)'); return }
    if (samRef.current.suggestion || samRef.current.waiting) { showFlash('Accept or reject the AI suggestion first'); return }
    const classIds = detOnlyActive && activeClassId ? [activeClassId] : null
    const variant = enhanced ? 'enhanced' : 'raw'
    updateDet({ waiting: true, error: null })
    log('detect_request', { payload: { n_labels: classIds ? 1 : project.classes.length, threshold: detThreshold, variant } })
    const t0 = performance.now()
    try {
      const r = await api.detect(imageId, { class_ids: classIds, threshold: detThreshold, variant,
                                            trial_uid: trial?.uid ?? null })
      const clientMs = Math.round(performance.now() - t0)
      log('detect_response', { payload: { client_ms: clientMs, infer_ms: r.infer_ms, n_boxes: r.detections.length,
                                          run_uid: r.run_uid } })
      updateDet({ waiting: false, list: r.detections, present: true,
                  last: { n: r.detections.length, ms: clientMs, labels: r.queries.length } })
      if (!r.detections.length) showFlash('Nothing found – try "more suggestions" under Search options, or outline the objects yourself')
    } catch (e) {
      log('detect_error', { payload: { client_ms: Math.round(performance.now() - t0), message: e.message, status: e.status } })
      updateDet({ waiting: false, error: e.message, ...(e.status === 503 ? { present: false, info: { error: e.message } } : {}) })
    }
  }

  // A box becomes an outline: SAM gets it as a box prompt; the label is preselected
  const outlineDetection = (d) => {
    if (!assistAllowed || disabled) return
    if (samRef.current.suggestion || samRef.current.waiting) { showFlash('Accept or reject the current outline first'); return }
    if (model.state === 'unavailable') { showFlash('SAM is not available, so boxes cannot be outlined'); return }
    setTool('sam')
    if (d.class_id) setActiveClassId(d.class_id)
    const [x, y, w, h] = d.box
    updateSam(EMPTY_SAM)
    requestSam({ box: [x, y, x + w, y + h], detectionUid: d.uid })
  }
  const outlineNext = () => {
    const d = detRef.current.list.find((x) => x.uid !== samRef.current.detectionUid)
    if (d) outlineDetection(d)
    else showFlash(detRef.current.list.length ? 'Finish the current outline first' : 'No boxes left – press G to find objects')
  }
  const dismissDetection = async (d) => {
    if (samRef.current.detectionUid === d.uid) { rejectSuggestion(); return }
    updateDet({ list: detRef.current.list.filter((x) => x.uid !== d.uid) })
    log('detection_reject', { payload: { detection_uid: d.uid, via: 'dismiss', class_id: d.class_id, score: d.score } })
    try { await api.rejectDetection(d.uid) } catch { /* already decided */ }
  }

  const convertToPolygon = async () => {
    const a = annsRef.current.find((x) => x.key === selectedKey)
    if (!a || a.kind !== 'mask') return
    try {
      const r = await api.maskToPolygon(a.rle)
      if (r.lossy && !window.confirm(`Converting changes the shape: ${r.message}.\nConvert anyway?`)) return
      apply(annsRef.current.map((x) => (x.key === a.key ? withBBox(markEdited({
        ...x, kind: 'polygon', polygon: r.polygon, rle: null, contours: null,
        derived_from: { op: 'mask_to_polygon', iou: r.iou, lossy: r.lossy, message: r.message },
      })) : x)))
      log('convert_to_polygon', { annotationUid: a.uid, suggestionUid: a.suggestion_uid,
                                  payload: { iou: r.iou, lossy: r.lossy } })
      setTool('select')
    } catch (e) { showFlash(e.message) }
  }

  const changeTool = (t) => {
    if (t === tool) return
    if (t === 'sam' && !assistAllowed) return
    if (tool === 'sam' && (samRef.current.suggestion || samRef.current.points.length)) rejectSuggestion('tool_change')
    setTool(t)
  }

  const toggleEnhance = () => {
    if (samRef.current.suggestion || samRef.current.points.length) rejectSuggestion('view_change')
    setEnhanced((v) => { log('enhance_toggle', { payload: { on: !v } }); return !v })
  }

  const toggleTag = async (cid) => {
    const next = tags.includes(cid) ? tags.filter((t) => t !== cid) : [...tags, cid]
    setTags(next)
    try {
      const r = await api.setTags(imageId, next)
      log('tags_change', { payload: { tags: next } })
      if (r.status) applyStatus(r.status)
    } catch (e) { showFlash(`Tags not saved: ${e.message}`); setTags(tags) }
  }

  // ---------------------------------------------------------------- keyboard
  useEffect(() => {
    const onDown = (e) => {
      if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return
      if (e.target.tagName === 'BUTTON') e.target.blur()
      if (finalizingRef.current || trial?.paused) return
      const k = e.key.toLowerCase()
      if (e.code === 'Space') { setPanning(true); e.preventDefault(); return }
      if ((e.ctrlKey || e.metaKey) && k === 's') { e.preventDefault(); save(); return }
      if ((e.ctrlKey || e.metaKey) && k === 'z') { e.preventDefault(); undo(); return }
      if (e.ctrlKey || e.metaKey || e.altKey) return
      if (tool === 'sam' && samRef.current.suggestion && k === 'enter') { e.preventDefault(); acceptSuggestion(); return }
      if (tool === 'sam' && k === 'escape' && (samRef.current.suggestion || samRef.current.points.length)) { rejectSuggestion(); return }
      if (k === 'v') changeTool('select')
      else if (k === 'b') changeTool('box')
      else if (k === 'p') changeTool('polygon')
      else if (k === 'a') changeTool('sam')
      else if (k === 'g' && assistAllowed) findObjects()
      else if (k === 'n' && assistAllowed) outlineNext()
      else if (k === 'e') toggleEnhance()
      else if (k === 'l') setShowLabels((v) => !v)
      else if (k === 'f') setFitSignal((n) => n + 1)
      else if (k === 's') save()
      else if (k === 'd') markDone()
      else if (k === 'delete' || k === 'backspace') { e.preventDefault(); deleteSelected() }
      else if (k === 'escape') setSelectedKey(null)
      else if (k === 'arrowright' && image?.next_id) goto(image.next_id)
      else if (k === 'arrowleft' && image?.prev_id) goto(image.prev_id)
      else if (/^[1-9]$/.test(k) && project) {
        const c = project.classes[Number(k) - 1]
        if (!c) return
        setActiveClassId(c.id)
        if (tool === 'select' && selectedKey) changeClass(selectedKey, c.id)
      }
    }
    const onUp = (e) => { if (e.code === 'Space') setPanning(false) }
    window.addEventListener('keydown', onDown)
    window.addEventListener('keyup', onUp)
    return () => { window.removeEventListener('keydown', onDown); window.removeEventListener('keyup', onUp) }
  })

  if (error && !image) return <div className="page"><p className="error">{error}</p></div>
  if (!image || !project) return <div className="page">Loading…</div>

  const counts = anns.reduce((m, a) => ({ ...m, [a.class_id]: (m[a.class_id] || 0) + 1 }), {})
  const derived = [...new Set(anns.map((a) => classById[a.class_id]?.name))].filter(Boolean).sort()
  const selected = anns.find((a) => a.key === selectedKey)
  const disabled = finalizing || !!trial?.paused
  const tools = [
    { id: 'sam', label: 'AI outline', key: 'A', show: assistAllowed, icon: ICONS.sam,
      tip: 'Click an object or drag a box; the AI draws its outline' },
    { id: 'select', label: 'Select and edit', key: 'V', show: true, icon: ICONS.select, tip: 'Select, move and edit objects' },
    { id: 'box', label: 'Box', key: 'B', show: true, icon: ICONS.box, tip: 'Draw a rectangle' },
    { id: 'polygon', label: 'Polygon', key: 'P', show: true, icon: ICONS.polygon, tip: 'Click points along the edge; click the first point or press Enter to finish' },
  ].filter((t) => t.show)
  const saveLabel = { saved: 'Saved', unsaved: 'Unsaved changes', saving: 'Saving…', failed: 'Save failed' }[saveState]
  const activeClass = classById[activeClassId]
  const busyAi = !!sam.suggestion || sam.waiting
  const pendingBoxes = det.list.filter((d) => d.uid !== sam.detectionUid)

  return (
    <div className="annotate">
      <div className="editor-top">
        <a className="back" {...linkProps(`#/project/${image.project_id}`)} title="Back to the project">← {project.name}</a>
        <span className="file-meta">
          <span className="name" title={image.filename}>{image.filename}</span>
          <span className="pos">{image.position} / {image.total} · {image.width}×{image.height}{image.split ? ` · ${image.split}` : ''}</span>
        </span>
        <span className="spacer" />
        <span className={`save-state ${saveState}`} title={saveError || 'Changes are saved when you leave the image'}>{saveLabel}</span>
        <button onClick={save} disabled={disabled || saveState === 'saved' || saveState === 'saving'}
                title={saveState === 'saved' ? 'Nothing to save' : 'Save now (S)'}>Save</button>
        <span className="nav-pair">
          <button disabled={!image.prev_id || disabled} onClick={() => goto(image.prev_id)}
                  title={image.prev_id ? 'Previous image (←)' : 'This is the first image'} aria-label="previous image">‹</button>
          <button disabled={!image.next_id || disabled} onClick={() => goto(image.next_id)}
                  title={image.next_id ? 'Next image without marking this one reviewed (→)' : 'This is the last image'}
                  aria-label="next image">›</button>
        </span>
        <button className="primary" onClick={markDone} disabled={disabled}
                title={busyAi ? 'Accept or reject the AI suggestion first' : 'Save, mark this image reviewed and open the next one (D)'}>
          {finalizing ? 'Finishing…' : 'Mark reviewed & next'} <kbd>D</kbd>
        </button>
      </div>
      {trial && preLabelled > 0 && (
        <div className="banner warn">Measured trial: this image already had {preLabelled} object(s) when you
          opened it. A fair comparison needs unlabelled images; use a project imported without labels and do not
          count this image.</div>
      )}
      {reopened && image.status !== 'done' && (
        <div className="banner warn">You changed a reviewed image, so it is back to "in progress" and will not be
          exported as reviewed. Check it and mark it reviewed again.</div>
      )}
      {saveState === 'failed' && <div className="banner error">Save failed: {saveError}. Your changes are still here; fix the problem and save again.</div>}
      {trial && trial.projectId !== image.project_id && (
        <div className="banner error">The running trial belongs to another project. End it before measuring here.</div>
      )}

      <div className="workspace">
        <nav className="tool-rail" aria-label="Tools">
          {tools.map((t) => (
            <button key={t.id} className={tool === t.id ? 'active' : ''} disabled={disabled}
                    onClick={() => changeTool(t.id)} title={`${t.label} (${t.key}) – ${t.tip}`} aria-label={t.label}>
              {t.icon}
            </button>
          ))}
          <hr />
          <button onClick={undo} disabled={disabled} title="Undo (Ctrl+Z)" aria-label="Undo">{ICONS.undo}</button>
        </nav>

        <div className="canvas-col">
          {(tool === 'polygon' || tool === 'box') && !disabled && (
            <p className="canvas-hint" role="status">
              {tool === 'polygon'
                ? 'Polygon: click points along the edge. Click the first point, double-click or press Enter to finish. '
                  + 'Backspace removes the last point, Esc cancels.'
                : 'Box: drag a rectangle around the object.'}
            </p>
          )}
          <AnnotationCanvas
            imageUrl={api.imageUrl(imageId, enhanced)} imgW={image.width} imgH={image.height}
            annotations={anns} classById={classById} selectedKey={selectedKey} tool={tool}
            panning={panning} disabled={disabled} fitSignal={fitSignal} showLabels={showLabels}
            sam={tool === 'sam' ? sam : null}
            detections={assistAllowed ? pendingBoxes : []}
            maskOpacity={maskOpacity} onViewChange={setZoom} zoomSignal={zoomSignal}
            onSelect={setSelectedKey} onCreate={onCreate} onChange={onChange}
            onEditStart={onEditStart} onEditEnd={onEditEnd}
            onPointerDown={() => log('pointer_down', { payload: { tool } })}
            onSamPrompt={requestSam} onInvalid={showFlash}
          />
          <div className="statusbar">
            <button className="quiet" onClick={() => setZoomSignal({ factor: 1 / 1.25, n: Date.now() })} aria-label="zoom out" title="Zoom out (Ctrl + scroll)">−</button>
            <span title="Zoom: Ctrl + scroll or pinch; scroll moves the image">{Math.round(zoom * 100)}%</span>
            <button className="quiet" onClick={() => setZoomSignal({ factor: 1.25, n: Date.now() })} aria-label="zoom in" title="Zoom in (Ctrl + scroll)">+</button>
            <button onClick={() => setFitSignal((n) => n + 1)} title="Fit the whole image (F)">Fit image</button>
            <span className="sep" />
            <label title="Show the name of every object (L); the selected object always shows its name">
              <input type="checkbox" checked={showLabels} onChange={(e) => setShowLabels(e.target.checked)} /> All labels
            </label>
            <label title="Fill strength of the outlines">
              Fill <input type="range" min="0" max="0.5" step="0.02" value={maskOpacity}
                          onChange={(e) => setMaskOpacity(Number(e.target.value))} aria-label="mask fill opacity" />
            </label>
            <label title={'Optional colour correction for underwater photos (E). Off by default; the original image is '
                          + 'never changed. When on, the AI also sees the corrected view.'}>
              <input type="checkbox" checked={enhanced} disabled={disabled} onChange={toggleEnhance} /> Underwater view
            </label>
            <span className="spacer" />
            <button className={showKeys ? 'active' : 'quiet'} onClick={() => setShowKeys((v) => !v)}>Shortcuts</button>
            <button className="quiet" onClick={() => setPanelOpen((v) => !v)} aria-expanded={panelOpen}
                    title={panelOpen ? 'Hide the side panel for a bigger canvas' : 'Show labels, objects and AI assist'}>
              {panelOpen ? 'Hide panel ›' : '‹ Show panel'}
            </button>
            {showKeys && (
              <div className="shortcuts" role="dialog" aria-label="Keyboard shortcuts">
                <dl>
                  {assistAllowed && <><dt><kbd>A</kbd></dt><dd>AI outline: click an object, right-click excludes, drag for a box</dd></>}
                  {assistAllowed && <><dt><kbd>G</kbd> · <kbd>N</kbd></dt><dd>find objects by label · review the next suggestion</dd></>}
                  <dt><kbd>Enter</kbd> · <kbd>Esc</kbd></dt><dd>accept · reject the AI suggestion (Enter also closes a polygon)</dd>
                  <dt><kbd>V</kbd> <kbd>B</kbd> <kbd>P</kbd></dt><dd>select · box · polygon</dd>
                  <dt><kbd>1</kbd>–<kbd>9</kbd></dt><dd>choose a label (in select mode: relabel the selected object)</dd>
                  <dt><kbd>Del</kbd> · <kbd>Ctrl+Z</kbd></dt><dd>delete selected · undo</dd>
                  <dt><kbd>D</kbd> · <kbd>S</kbd></dt><dd>mark reviewed &amp; next · save</dd>
                  <dt><kbd>←</kbd> <kbd>→</kbd></dt><dd>previous / next image</dd>
                  <dt>Ctrl + scroll</dt><dd>zoom (or pinch); scroll or <kbd>Space</kbd>+drag moves the image</dd>
                  <dt><kbd>F</kbd> · <kbd>L</kbd> · <kbd>E</kbd></dt><dd>fit · all labels · underwater view</dd>
                </dl>
              </div>
            )}
          </div>
        </div>

        <aside className={`sidebar${panelOpen ? '' : ' collapsed'}`} aria-hidden={!panelOpen}>
          {assistAllowed && (
            <section className="side-section ai-panel">
              <div className="section-head">
                <h3>AI assist</h3>
                <span className={`model-dot ${model.state}`}
                      title={model.state === 'ready' ? `Outline model ready${model.info?.device ? ` on ${model.info.device}` : ''}` : ''}>
                  {model.state === 'ready' && `Model ready${model.info?.device ? ` · ${model.info.device}` : ''}`}
                  {model.state === 'loading' && 'Loading model…'}
                  {model.state === 'unknown' && 'Checking…'}
                  {model.state === 'unavailable' && 'Unavailable'}
                </span>
              </div>
              {model.state === 'unavailable' && (
                <p className="attention">The outline model is not available: {model.info?.error || 'checkpoint missing'}.
                  Manual tools still work.</p>
              )}
              <div className="ai-actions">
                <button className={tool === 'sam' ? 'active' : ''} disabled={disabled} onClick={() => changeTool('sam')}
                        title="Click an object or drag a box; the AI draws the outline (A)">Outline object <kbd>A</kbd></button>
                <button onClick={findObjects}
                        disabled={disabled || det.waiting || det.present === false || !project.classes.length || busyAi}
                        title={det.present === false ? `Object finder not installed${det.info?.error ? `: ${det.info.error}` : ''}`
                          : busyAi ? 'Accept or reject the current suggestion first'
                            : 'Look for the project labels in this image (G)'}>
                  {det.waiting ? 'Searching…' : 'Find objects'} <kbd>G</kbd>
                </button>
              </div>
              {tool === 'sam' && !sam.suggestion && !sam.waiting && (
                <p className="tool-hint">Click an object, or drag a box around it. Right-click marks an area that does
                  not belong to it.</p>
              )}
              {sam.waiting && <p className="tool-hint">Drawing the outline…</p>}
              {sam.error && <p className="error small">{sam.error}</p>}

              {sam.suggestion && (
                <div className="review-card" aria-live="polite">
                  <div className="review-head">Review suggestion
                    <span title={sam.suggestion.cached ? '' : 'includes encoding this image once'}>
                      score {sam.suggestion.score.toFixed(2)} · {sam.suggestion.clientMs} ms
                    </span>
                  </div>
                  <label className="review-label">
                    <i style={{ background: activeClass?.color || '#999' }} />
                    Label
                    <select value={activeClassId ?? ''} disabled={disabled} aria-label="label for this suggestion"
                            onChange={(e) => setActiveClassId(Number(e.target.value))}>
                      {project.classes.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                    </select>
                  </label>
                  <div className="review-actions">
                    <button className="primary" disabled={disabled} onClick={acceptSuggestion}>
                      Accept as {activeClass?.name || '…'} <kbd>Enter</kbd>
                    </button>
                    <button disabled={disabled} onClick={() => rejectSuggestion()}>Reject <kbd>Esc</kbd></button>
                  </div>
                  <p className="tool-hint">Refine: click a missing part, right-click a part that does not belong.</p>
                </div>
              )}

              {det.present !== false && (det.waiting || det.error || det.last || det.list.length > 0) && (
                <div className="det-block">
                  <div className="det-head">
                    <h4>Suggested objects</h4>
                    {det.last && <span className="muted small">{det.last.n} found · {(det.last.ms / 1000).toFixed(1)} s</span>}
                  </div>
                  {det.waiting && <p className="tool-hint">Looking for {detOnlyActive ? `"${activeClass?.name}"` : `${project.classes.length} labels`}…
                    The first search loads the model.</p>}
                  {det.error && <p className="error small">{det.error}</p>}
                  {det.list.length > 0 && (
                    <>
                      <ul className="det-list">
                        {det.list.map((d) => (
                          <li key={d.uid} className={sam.detectionUid === d.uid ? 'active' : ''}>
                            <i style={{ background: classById[d.class_id]?.color || '#999' }} />
                            <span>{classById[d.class_id]?.name || d.query}</span>
                            <span className="score" title="detector score">{d.score.toFixed(2)}</span>
                            <button onClick={() => outlineDetection(d)} disabled={disabled || busyAi}
                                    title={busyAi ? 'Finish the current suggestion first' : 'Outline this object with the AI'}>Review</button>
                            <button className="link" title="Not an object: dismiss this suggestion"
                                    aria-label="dismiss" onClick={() => dismissDetection(d)}>×</button>
                          </li>
                        ))}
                      </ul>
                      <button className="wide" onClick={outlineNext} disabled={disabled || busyAi}
                              title={busyAi ? 'Accept or reject the current suggestion first' : 'Review the best remaining suggestion (N)'}>
                        Review next suggestion <kbd>N</kbd>
                      </button>
                    </>
                  )}
                  {det.last && !det.list.length && !det.waiting && <p className="tool-hint">No suggestions left.</p>}
                </div>
              )}
              {det.present !== false && (
                <details className="det-options model-details">
                  <summary>Search options</summary>
                  <div className="inline">
                    <select value={detThreshold} onChange={(e) => setDetThreshold(Number(e.target.value))}
                            title="Minimum score of a suggested box" aria-label="search sensitivity">
                      <option value={0.4}>fewer suggestions</option>
                      <option value={0.3}>normal</option>
                      <option value={0.2}>more suggestions</option>
                    </select>
                  </div>
                  <label className="small check">
                    <input type="checkbox" checked={detOnlyActive} onChange={(e) => setDetOnlyActive(e.target.checked)} />
                    only the selected label ({activeClass?.name || '–'})
                  </label>
                </details>
              )}
              <details className="model-details">
                <summary>Model details</summary>
                <p>Outlines: SAM ViT-B, run locally{model.info?.device ? ` on ${model.info.device}` : ''}
                  {model.state !== 'ready' ? ` (${model.state})` : ''}.</p>
                <p>Object finder: {det.present === false ? `not available${det.info?.error ? ` – ${det.info.error}` : ''}`
                  : `Grounding DINO${det.info?.device ? ` on ${det.info.device}` : ''}, run locally${det.info?.loaded ? '' : ' (loads on first search)'}`}.</p>
                <p>Images never leave this computer.</p>
              </details>
            </section>
          )}

          <section className="side-section">
            <div className="section-head"><h3>Labels</h3><span className="muted small">{anns.length} objects</span></div>
            {!project.classes.length && (
              <p className="attention">This project has no labels yet. Add them on the{' '}
                <a {...linkProps(`#/project/${project.id}`)}>project page</a>.</p>
            )}
            <div className="class-list">
              {project.classes.map((c, i) => (
                <button key={c.id} className={`class-row ${activeClassId === c.id ? 'active' : ''}`} disabled={disabled}
                        onClick={() => { setActiveClassId(c.id); if (tool === 'select' && selectedKey) changeClass(selectedKey, c.id) }}>
                  <i style={{ background: c.color }} />
                  <span>{c.name}</span>
                  <span className="count">{counts[c.id] || 0}{i < 9 ? <> · <kbd>{i + 1}</kbd></> : null}</span>
                </button>
              ))}
            </div>
          </section>

          <section className="side-section">
            <div className="section-head"><h3>Objects ({anns.length})</h3></div>
            <div className="ann-list">
              {anns.map((a, i) => (
                <div key={a.key} className={`ann-row ${a.key === selectedKey ? 'active' : ''}`}
                     onClick={() => { setSelectedKey(a.key); changeTool('select') }}>
                  <i style={{ background: classById[a.class_id]?.color }} />
                  <span>#{i + 1} {a.kind}{a.origin === 'sam' ? ` · AI${a.edited ? ' (edited)' : ''}` : ''}</span>
                  <select value={a.class_id} disabled={disabled} onClick={(e) => e.stopPropagation()}
                          aria-label={`label of object ${i + 1}`}
                          onChange={(e) => changeClass(a.key, Number(e.target.value))}>
                    {project.classes.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                  </select>
                </div>
              ))}
              {!anns.length && <p className="muted small">Nothing labelled yet. {assistAllowed
                ? 'Use Outline object or Find objects above, or draw with the tools on the left.'
                : 'Draw objects with the tools on the left.'}</p>}
            </div>
            {selected && (
              <div className="selected-card">
                <strong>Selected: #{anns.indexOf(selected) + 1} {classById[selected.class_id]?.name}</strong>
                <span className="muted"> · {selected.kind}{selected.origin === 'sam' ? ', AI outline' : ', drawn'}</span>
                <div className="inline">
                  <button className="danger" disabled={disabled} onClick={deleteSelected} title="Delete this object (Del)">Delete</button>
                  {selected.kind === 'mask' && (
                    <button disabled={disabled} onClick={convertToPolygon}
                            title="Replace the mask by an editable polygon; the shape change is measured and stored">
                      Convert to polygon
                    </button>
                  )}
                </div>
                {selected.derived_from && <p className="muted small">Converted from mask: {selected.derived_from.message}</p>}
              </div>
            )}
          </section>

          <details className="side-section">
            <summary><h3>Whole-image tags</h3></summary>
            <div className="tag-grid">
              {project.classes.map((c) => (
                <label key={c.id} className="check small">
                  <input type="checkbox" checked={tags.includes(c.id)} disabled={disabled} onChange={() => toggleTag(c.id)} />
                  {c.name}
                </label>
              ))}
            </div>
            <p className="muted small">From objects: {derived.length ? derived.join(', ') : '–'}
              {image.status !== 'done' && ' (not reviewed yet)'}</p>
          </details>
        </aside>
      </div>
      {flash && <p className="flash ok">{flash}</p>}
      {error && <p className="flash error">{error}</p>}
    </div>
  )
}

const svg = (d) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"
       aria-hidden="true">{d}</svg>
)
const ICONS = {
  sam: svg(<><path d="M12 3l1.6 3.9L17.5 8l-3.9 1.6L12 13.5l-1.6-3.9L6.5 8l3.9-1.1z" /><path d="M5 15c2 4 12 4 14 0" strokeDasharray="2 2.5" /></>),
  select: svg(<path d="M5 3l14 8-6 1.5L10 19z" />),
  box: svg(<rect x="4.5" y="6" width="15" height="12" rx="1" />),
  polygon: svg(<><path d="M5 17l3-11 9 3 2 8z" /><circle cx="5" cy="17" r="1.4" /><circle cx="8" cy="6" r="1.4" /><circle cx="17" cy="9" r="1.4" /><circle cx="19" cy="17" r="1.4" /></>),
  undo: svg(<><path d="M9 7L4 12l5 5" /><path d="M4 12h10a6 6 0 010 12" transform="translate(0 -6)" /></>),
}
