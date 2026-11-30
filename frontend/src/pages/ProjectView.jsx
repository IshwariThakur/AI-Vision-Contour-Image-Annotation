import React, { useEffect, useRef, useState } from 'react'
import { api } from '../api.js'
import { linkProps, navigate } from '../nav.js'
import { startTrial } from '../trial.js'
import { useTrial } from '../hooks.js'
import { flush, logEvent } from '../logger.js'

const CHUNK = 20
const FORMATS = [
  ['coco', 'COCO JSON – boxes, polygons and masks (RLE), per split'],
  ['yolo-detect', 'YOLO detection – every object as a box'],
  ['yolo-seg', 'YOLO segmentation – polygons and masks only'],
  ['semantic', 'Semantic segmentation – class map PNG per image'],
  ['instance', 'Instance segmentation – id map PNG + COCO'],
  ['classification', 'Image classification – tags and classes per image'],
]

function TrialCard({ project }) {
  const trial = useTrial()
  const [participant, setParticipant] = useState('')
  const [mode, setMode] = useState('manual')
  const [error, setError] = useState('')

  if (trial) {
    return (
      <section className="card">
        <h2>Study trial</h2>
        <p>Running: participant <strong>{trial.participant}</strong>, mode <strong>{trial.mode}</strong>
          {trial.projectId !== project.id && <span className="error"> (belongs to another project)</span>}.</p>
        <p className="muted small">End it in the top bar. The mode is fixed for the whole trial.</p>
      </section>
    )
  }
  const start = async (e) => {
    e.preventDefault()
    if (!participant.trim()) { setError('Enter a participant id, e.g. P01'); return }
    try {
      await startTrial({ projectId: project.id, participant: participant.trim(), mode })
      logEvent('trial_start', { imageId: null, payload: { mode } })
      flush({ force: true })
    } catch (err) { setError(err.message) }
  }
  return (
    <section className="card">
      <h2>Study trial</h2>
      <p className="muted small">Measures annotation effort for a participant. Manual trials hide every AI tool (the
        server also refuses model requests); assisted trials offer the AI tools. Each image counts from opening it
        to marking it reviewed.</p>
      <form className="inline" onSubmit={start}>
        <input value={participant} onChange={(e) => { setParticipant(e.target.value); setError('') }}
               placeholder="participant id" style={{ width: 130 }} />
        <select value={mode} onChange={(e) => setMode(e.target.value)}>
          <option value="manual">Manual</option>
          <option value="assisted">Assisted (AI tools)</option>
        </select>
        <button type="submit" className="primary">Start trial</button>
      </form>
      {error && <p className="error">{error}</p>}
    </section>
  )
}

function ExportCard({ projectId }) {
  const [format, setFormat] = useState('coco')
  const [onlyDone, setOnlyDone] = useState(true)
  const [busy, setBusy] = useState(false)
  const [decision, setDecision] = useState(null)
  const [error, setError] = useState('')

  // skips: decisions the user already made for this export ({ box_only: 'skip', unconvertible: 'skip' })
  const run = async (skips = {}) => {
    setBusy(true); setError(''); setDecision(null)
    try {
      const res = await fetch(api.exportUrl(projectId, format, onlyDone, skips))
      if (res.status === 409) { setDecision({ ...(await res.json()), skips }); return }
      if (!res.ok) {
        let msg = res.statusText
        try { msg = (await res.json()).detail } catch { /* not json */ }
        throw new Error(msg)
      }
      const blob = await res.blob()
      const name = (res.headers.get('Content-Disposition') || '').match(/filename="(.+)"/)?.[1] || `export_${format}.zip`
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url; a.download = name; a.click()
      setTimeout(() => URL.revokeObjectURL(url), 5000)
    } catch (e) { setError(e.message) } finally { setBusy(false) }
  }

  return (
    <section className="card">
      <h2>Export</h2>
      <p className="muted small">Download the reviewed annotations in a standard format, with the images.</p>
      <select value={format} onChange={(e) => { setFormat(e.target.value); setDecision(null) }} style={{ width: '100%' }}
              aria-label="Export format">
        {FORMATS.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
      </select>
      <div className="inline">
        <label className="check">
          <input type="checkbox" checked={onlyDone} onChange={(e) => setOnlyDone(e.target.checked)} />
          only reviewed images
        </label>
        <button onClick={() => run()} disabled={busy}>{busy ? 'Preparing…' : 'Download .zip'}</button>
      </div>
      {decision && (
        <div className="decision">
          <p>{decision.detail}</p>
          {decision.objects?.length > 0 && (
            <ul className="small">
              {decision.objects.slice(0, 10).map((o) => (
                <li key={o.uid}>
                  <a {...linkProps(`#/annotate/${o.image_id}`)}>{o.image}</a> · {o.class} · {o.problem}
                </li>
              ))}
              {decision.objects.length > 10 && <li>… and {decision.objects.length - 10} more</li>}
            </ul>
          )}
          <button onClick={() => run({ ...decision.skips, [decision.decision]: 'skip' })}>
            {decision.decision === 'unconvertible'
              ? 'Export without these objects (listed in the report)'
              : 'Export without the box-only objects'}
          </button>
        </div>
      )}
      {error && <p className="error">{error}</p>}
      <p className="muted small">Every zip includes export_report.json (splits, skipped objects, conversion errors).</p>
    </section>
  )
}

// The project's own labels: add, rename, delete. A label in use cannot simply be
// deleted (its objects would be lost); it can be merged into another label.
function LabelsCard({ project, onChange }) {
  const [newName, setNewName] = useState('')
  const [managing, setManaging] = useState(false)
  const [edits, setEdits] = useState({})
  const [merge, setMerge] = useState(null)      // { id, name, n_objects, n_tags, target }
  const [error, setError] = useState('')
  const [note, setNote] = useState('')

  const run = async (fn, okNote = '') => {
    setError(''); setNote('')
    try { await fn(); setNote(okNote); onChange() } catch (e) { setError(e.message) }
  }
  const add = (e) => {
    e.preventDefault()
    if (!newName.trim()) return
    run(async () => { await api.addClass(project.id, newName.trim()); setNewName('') })
  }
  const rename = (c) => run(async () => {
    await api.renameClass(c.id, edits[c.id])
    setEdits(({ [c.id]: _, ...rest }) => rest)
  }, `Renamed "${c.name}" to "${edits[c.id].trim()}". Its objects keep the label.`)
  const remove = (c) => {
    if (c.n_objects || c.n_tags) {
      const others = project.classes.filter((o) => o.id !== c.id)
      setMerge({ ...c, target: others[0]?.id ?? '' })
      return
    }
    if (!window.confirm(`Delete the unused label "${c.name}"?`)) return
    run(() => api.deleteClass(c.id), `Deleted "${c.name}".`)
  }
  const doMerge = () => {
    const target = project.classes.find((o) => o.id === Number(merge.target))
    if (!target) return
    if (!window.confirm(`Move ${merge.n_objects} object(s) and ${merge.n_tags} image tag(s) from "${merge.name}" `
                        + `to "${target.name}", then delete "${merge.name}"? Reviewed images stay reviewed.`)) return
    const m = merge
    setMerge(null)
    run(() => api.deleteClass(m.id, target.id), `Moved everything from "${m.name}" to "${target.name}" and deleted "${m.name}".`)
  }

  return (
    <section className="card">
      <div className="card-head">
        <h2>Labels</h2>
        <button className="link" onClick={() => { setManaging((v) => !v); setMerge(null) }}>
          {managing ? 'Done managing' : 'Rename / delete'}
        </button>
      </div>
      {!managing && (
        <div className="chips">
          {project.classes.map((c, i) => (
            <span key={c.id} className="chip" style={{ borderColor: c.color }}>
              <i style={{ background: c.color }} />{i < 9 ? `${i + 1} · ` : ''}{c.name}
            </span>
          ))}
          {!project.classes.length && <span className="muted">No labels yet. Add the names you want to use.</span>}
        </div>
      )}
      {managing && (
        <div className="label-list">
          {project.classes.map((c) => {
            const value = edits[c.id] ?? c.name
            const changed = value.trim() && value.trim() !== c.name
            return (
              <div key={c.id} className="label-row">
                <i style={{ background: c.color }} />
                <input value={value} aria-label={`name of ${c.name}`}
                       onChange={(e) => setEdits((x) => ({ ...x, [c.id]: e.target.value }))}
                       onKeyDown={(e) => { if (e.key === 'Enter' && changed) rename(c) }} />
                <span className="muted small" title="objects · whole-image tags">{c.n_objects} obj · {c.n_tags} tags</span>
                <button disabled={!changed} onClick={() => rename(c)}>Rename</button>
                <button className="danger" onClick={() => remove(c)}>Delete</button>
              </div>
            )
          })}
          {merge && (
            <div className="decision">
              <p>"{merge.name}" is used by {merge.n_objects} object(s) and {merge.n_tags} image tag(s), so it cannot
                just be deleted. Move them to another label first:</p>
              {project.classes.length > 1 ? (
                <>
                  <select value={merge.target} onChange={(e) => setMerge({ ...merge, target: e.target.value })}>
                    {project.classes.filter((o) => o.id !== merge.id).map((o) => <option key={o.id} value={o.id}>{o.name}</option>)}
                  </select>
                  <button onClick={doMerge}>Move and delete</button>
                </>
              ) : <p className="muted">Add another label first.</p>}
              <button className="link" onClick={() => setMerge(null)}>Cancel</button>
            </div>
          )}
        </div>
      )}
      <form className="inline" onSubmit={add}>
        <input value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="new label, e.g. shoe" />
        <button type="submit">Add</button>
      </form>
      {note && <p className="ok small">{note}</p>}
      {error && <p className="error small">{error}</p>}
    </section>
  )
}

const STATUS = { new: 'Not started', in_progress: 'In progress', done: 'Reviewed' }
const FILTERS = [['all', 'All'], ['new', 'Not started'], ['in_progress', 'In progress'], ['done', 'Reviewed']]

function ProjectMenu({ onDelete }) {
  const [open, setOpen] = useState(false)
  const ref = useRef(null)
  useEffect(() => {
    if (!open) return undefined
    const close = (e) => { if (!ref.current?.contains(e.target)) setOpen(false) }
    window.addEventListener('mousedown', close)
    return () => window.removeEventListener('mousedown', close)
  }, [open])
  return (
    <div className="menu-wrap" ref={ref}>
      <button className="quiet" aria-label="Project settings" title="Project settings" onClick={() => setOpen((v) => !v)}>⋯</button>
      {open && (
        <div className="menu" role="menu">
          <button className="danger" role="menuitem" onClick={() => { setOpen(false); onDelete() }}>Delete project…</button>
        </div>
      )}
    </div>
  )
}

export default function ProjectView({ projectId }) {
  const [project, setProject] = useState(null)
  const [images, setImages] = useState([])
  const [filter, setFilter] = useState('all')
  const [tab, setTab] = useState('images')
  const [progress, setProgress] = useState(null)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const fileInput = useRef(null)

  const load = async () => {
    try {
      const [p, imgs] = await Promise.all([api.getProject(projectId), api.listImages(projectId)])
      setProject(p)
      setImages(imgs)
    } catch (e) { setError(e.message) }
  }
  useEffect(() => { load() }, [projectId])

  const upload = async (fileList) => {
    const files = Array.from(fileList).filter((f) => f.type.startsWith('image/') || /\.(tif|tiff)$/i.test(f.name))
    if (!files.length) { setError('No image files selected'); return }
    setTab('images')
    setError(''); setMessage('')
    let added = 0, skipped = 0
    const errors = []
    for (let i = 0; i < files.length; i += CHUNK) {
      setProgress(`Uploading ${Math.min(i + CHUNK, files.length)} / ${files.length}…`)
      try {
        const res = await api.uploadImages(projectId, files.slice(i, i + CHUNK))
        added += res.added.length
        skipped += res.skipped_duplicates.length
        errors.push(...res.errors)
      } catch (e) { errors.push(e.message) }
    }
    setProgress(null)
    setMessage(`Added ${added} image${added === 1 ? '' : 's'}${skipped ? `, skipped ${skipped} duplicates` : ''}.`)
    if (errors.length) setError(errors.slice(0, 3).join(' · '))
    load()
  }

  const deleteImage = async (im) => {
    const what = im.n_annotations ? ` and its ${im.n_annotations} object(s)` : ''
    if (!window.confirm(`Delete "${im.filename}"${what} from this project?`)) return
    setError(''); setMessage('')
    try { await api.deleteImage(im.id); setMessage(`Deleted "${im.filename}".`); load() }
    catch (e) { setError(e.message) }
  }

  const covers = project?.chosen_cover_ids || []
  const toggleCover = async (im) => {
    const next = covers.includes(im.id) ? covers.filter((x) => x !== im.id) : [...covers, im.id]
    setError(''); setMessage('')
    try {
      await api.setCovers(projectId, next)
      setMessage(next.length ? `Project card shows ${next.length} chosen image${next.length === 1 ? '' : 's'}.`
        : 'Project card shows the first images again.')
      load()
    } catch (e) { setError(e.message) }
  }

  const remove = async () => {
    if (!window.confirm(`Delete project "${project.name}" with all images, annotations and logs? This cannot be undone.`)) return
    await api.deleteProject(projectId)
    navigate('#/')
  }

  if (!project) return <div className="page">{error ? <p className="error">{error}</p> : <p className="muted">Loading…</p>}</div>

  const shown = images.filter((im) => filter === 'all' || im.status === filter)
  const firstTodo = images.find((im) => im.status !== 'done')
  const splitText = Object.entries(project.splits || {}).map(([k, v]) => `${k} ${v}`).join(' · ')
  const pct = project.n_images ? Math.round((100 * project.n_done) / project.n_images) : 0
  const pick = () => fileInput.current?.click()
  const dropProps = {
    onDragOver: (e) => { e.preventDefault(); setDragOver(true) },
    onDragLeave: () => setDragOver(false),
    onDrop: (e) => { e.preventDefault(); setDragOver(false); upload(e.dataTransfer.files) },
    onClick: pick,
  }

  return (
    <div className="page">
      <input ref={fileInput} type="file" accept="image/*,.tif,.tiff" multiple hidden
             onChange={(e) => { upload(e.target.files); e.target.value = '' }} />
      <div className="page-head">
        <div>
          <a {...linkProps('#/')} className="crumb">← Projects</a>
          <h1>{project.name}</h1>
          <div className="head-progress">
            <div className="progress"><span style={{ width: `${pct}%` }} /></div>
            <span>{project.n_done} of {project.n_images} reviewed · {project.n_annotations} objects
              {splitText && <> · splits: {splitText}</>}</span>
          </div>
        </div>
        <div className="actions">
          <button onClick={pick} disabled={!!progress}>Upload images</button>
          {firstTodo
            ? <a className="button primary" {...linkProps(`#/annotate/${firstTodo.id}`)}>Continue annotating →</a>
            : project.n_images > 0 && <span className="muted small">All images reviewed ✓</span>}
          <ProjectMenu onDelete={remove} />
        </div>
      </div>

      <div className="tabs" role="tablist">
        {[['images', 'Images', images.length], ['labels', 'Labels', project.classes.length],
          ['study', 'Study', null], ['export', 'Export', null]].map(([id, label, n]) => (
          <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? 'active' : ''} onClick={() => setTab(id)}>
            {label}{n !== null && <span className="count">{n}</span>}
          </button>
        ))}
      </div>

      {message && <p className="ok small">{message}</p>}
      {error && <p className="error small">{error}</p>}

      {tab === 'images' && (
        images.length === 0 ? (
          <section className={`dropzone big ${dragOver ? 'over' : ''}`} {...dropProps}>
            <strong>{progress || 'Upload your first images'}</strong>
            <span>Drop image files here or click to choose them (JPEG, PNG, WebP, BMP, TIFF).</span>
          </section>
        ) : (
          <>
            <section className={`dropzone ${dragOver ? 'over' : ''}`} {...dropProps}>
              {progress || <>Drop more images here or <span className="ok">click to upload</span></>}
            </section>
            <div className="filters">
              {FILTERS.map(([f, label]) => (
                <button key={f} className={filter === f ? 'active' : ''} onClick={() => setFilter(f)}>
                  {label} ({f === 'all' ? images.length : images.filter((i) => i.status === f).length})
                </button>
              ))}
            </div>
            <div className="thumbs">
              {shown.map((im) => (
                <a key={im.id} className="thumb" {...linkProps(`#/annotate/${im.id}`)}>
                  <img src={api.thumbUrl(im.id)} loading="lazy" alt={im.filename} />
                  {im.split && <span className="split-tag">{im.split}</span>}
                  <span className="thumb-info">
                    <span className="thumb-name" title={im.filename}>{im.filename}</span>
                    <span className={`thumb-state ${im.status}`}>
                      {im.status === 'done' ? '✓ ' : ''}{STATUS[im.status]}
                      {' · '}{im.empty_confirmed ? 'nothing present' : `${im.n_annotations} object${im.n_annotations === 1 ? '' : 's'}`}
                    </span>
                  </span>
                  {(() => {
                    const k = covers.indexOf(im.id)
                    const full = k < 0 && covers.length >= 4
                    return (
                      <button className={`thumb-cover${k >= 0 ? ' on' : ''}`} disabled={full} aria-pressed={k >= 0}
                              title={k >= 0 ? 'Shown on the project card; click to remove'
                                : full ? 'The card already shows 4 chosen images; remove one first'
                                  : 'Show this image on the project card'}
                              onClick={(e) => { e.preventDefault(); e.stopPropagation(); toggleCover(im) }}>
                        {k >= 0 ? `Cover ${k + 1}` : 'Use as cover'}
                      </button>
                    )
                  })()}
                  <button className="thumb-delete" title="Delete this image" aria-label={`delete ${im.filename}`}
                          onClick={(e) => { e.preventDefault(); e.stopPropagation(); deleteImage(im) }}>×</button>
                </a>
              ))}
            </div>
            {!shown.length && <p className="muted">No images in this filter.</p>}
          </>
        )
      )}
      {tab === 'labels' && <div className="tab-panel"><LabelsCard project={project} onChange={load} /></div>}
      {tab === 'study' && <div className="tab-panel"><TrialCard project={project} /></div>}
      {tab === 'export' && <div className="tab-panel"><ExportCard projectId={projectId} /></div>}
    </div>
  )
}
