import React, { useEffect, useRef, useState } from 'react'
import { api } from '../api.js'
import { linkProps, navigate } from '../nav.js'

function NewProjectDialog({ onClose }) {
  const [name, setName] = useState('')
  const [classes, setClasses] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const first = useRef(null)
  useEffect(() => {
    first.current?.focus()
    const onKey = (e) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const create = async (e) => {
    e.preventDefault()
    if (!name.trim()) { setError('Give the project a name first'); return }
    setBusy(true)
    try {
      const list = classes.split(',').map((c) => c.trim()).filter(Boolean)
      const p = await api.createProject(name.trim(), list)
      navigate(`#/project/${p.id}`)
    } catch (err) { setError(err.message); setBusy(false) }
  }

  return (
    <div className="dialog-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <form className="dialog form" onSubmit={create} role="dialog" aria-label="New project">
        <h2>New project</h2>
        <label>Name
          <input ref={first} value={name} onChange={(e) => { setName(e.target.value); setError('') }}
                 placeholder="e.g. Shop products, Garden plants, Marine debris" />
        </label>
        <label>Labels
          <span className="hint">Your own names, comma separated. You can add, rename or delete them later.</span>
          <input value={classes} onChange={(e) => setClasses(e.target.value)} placeholder="e.g. shoe, bag, watch" />
        </label>
        {error && <p className="error small">{error}</p>}
        <div className="dialog-actions">
          <button type="button" onClick={onClose}>Cancel</button>
          <button type="submit" className="primary" disabled={busy}>{busy ? 'Creating…' : 'Create project'}</button>
        </div>
      </form>
    </div>
  )
}

function ProjectCard({ p }) {
  const covers = p.cover_ids || []
  const pct = p.n_images ? Math.round((100 * p.n_done) / p.n_images) : 0
  const complete = p.n_images > 0 && p.n_done === p.n_images
  const state = !p.n_images ? 'No images yet' : complete ? '\u2713 Reviewed' : `${p.n_images - p.n_done} to review`
  return (
    <a className="project-card" {...linkProps(`#/project/${p.id}`)}>
      <div className={`contact-sheet n${Math.min(covers.length, 4)}`}>
        {covers.map((id) => <img key={id} src={api.thumbUrl(id)} alt="" loading="lazy" />)}
        {!covers.length && <span className="none">Upload images to start</span>}
      </div>
      <div className="project-body">
        <strong title={p.name}>{p.name}</strong>
        <span className="project-meta">{p.n_images} image{p.n_images === 1 ? "" : "s"} · {p.n_done} reviewed</span>
        {/* finished projects need no bar; the empty row keeps every card the same height */}
        <div className={`progress${complete ? ' done' : ''}`} aria-hidden={complete}
             aria-label={complete ? undefined : `${pct}% reviewed`}><span style={{ width: `${pct}%` }} /></div>
        <div className="project-foot"><span className={complete ? 'complete' : ''}>{state}</span><span className="open">Open project →</span></div>
      </div>
    </a>
  )
}

export default function Projects() {
  const [projects, setProjects] = useState(null)
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState(() => { try { return localStorage.getItem('contour.sort') || 'name' } catch { return 'name' } })
  const changeSort = (v) => { setSort(v); try { localStorage.setItem('contour.sort', v) } catch { /* storage off */ } }
  const [creating, setCreating] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => { api.listProjects().then(setProjects).catch((e) => setError(e.message)) }, [])

  const order = {
    name: (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' }),
    updated: (a, b) => (b.updated_at || '').localeCompare(a.updated_at || '') || b.id - a.id,
    todo: (a, b) => (b.n_images - b.n_done) - (a.n_images - a.n_done) || a.name.localeCompare(b.name),
  }
  const shown = (projects || []).filter((p) => p.name.toLowerCase().includes(query.trim().toLowerCase()))
    .sort(order[sort] || order.name)

  return (
    <div className="page">
      <div className="page-head">
        <h1>Projects</h1>
        <button className="primary" onClick={() => setCreating(true)}>+ New project</button>
      </div>
      {error && <p className="error">{error}</p>}

      {projects && projects.length > 0 && (
        <>
          <div className="toolbar-row">
            <input type="search" value={query} onChange={(e) => setQuery(e.target.value)}
                   placeholder="Search projects" aria-label="Search projects" />
            <span className="muted small">{shown.length === projects.length
              ? `${projects.length} project${projects.length === 1 ? '' : 's'}`
              : `${shown.length} of ${projects.length} projects`}</span>
            <span className="spacer" />
            <label className="sort small">Sort
              <select value={sort} onChange={(e) => changeSort(e.target.value)} aria-label="Sort projects">
                <option value="name">Name (A–Z)</option>
                <option value="updated">Recently updated</option>
                <option value="todo">Most to review</option>
              </select>
            </label>
          </div>
          <div className="project-list">
            {shown.map((p) => <ProjectCard key={p.id} p={p} />)}
          </div>
          {!shown.length && <p className="muted">No project matches “{query}”.</p>}
        </>
      )}

      {projects && projects.length === 0 && (
        <div className="card empty">
          <h2>Create your first project</h2>
          <p>Upload any kind of image, name your own labels, and let the local AI model outline objects for you
            to check.</p>
          <button className="primary" onClick={() => setCreating(true)}>+ New project</button>
        </div>
      )}
      {creating && <NewProjectDialog onClose={() => setCreating(false)} />}
    </div>
  )
}
