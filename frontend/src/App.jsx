import React, { useEffect, useState } from 'react'
import Projects from './pages/Projects.jsx'
import ProjectView from './pages/ProjectView.jsx'
import Annotate from './pages/Annotate.jsx'
import { endTrial, setPaused } from './trial.js'
import { runGuard } from './nav.js'
import { useTrial } from './hooks.js'
import { flush, logEvent, subscribeLog } from './logger.js'
import { linkProps } from './nav.js'

// Tiny hash router: #/  ·  #/project/:id  ·  #/annotate/:imageId
function useHash() {
  const [hash, setHash] = useState(window.location.hash)
  useEffect(() => {
    const onChange = () => setHash(window.location.hash)
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])
  return hash
}

function TrialBar({ home }) {
  const trial = useTrial()
  const [log, setLog] = useState({ pending: 0, lastError: null })
  useEffect(() => subscribeLog(setLog), [])

  const pause = () => { logEvent('pause'); setPaused(true); flush({ force: true }) }
  const resume = () => { logEvent('resume'); setPaused(false) }
  const end = async () => {
    if (!window.confirm('End this trial? The current image is saved first. Images you did not mark reviewed do not '
                        + 'count as finished tasks. A new trial starts a new record.')) return
    if (!(await runGuard())) {
      window.alert('The current image could not be saved, so the trial is still running. Fix the problem and try again.')
      return
    }
    logEvent('trial_end')
    await flush({ force: true })
    await endTrial()
  }

  return (
    <div className="trialbar">
      {trial ? (
        <>
          <span className={`badge ${trial.mode}`}>Trial {trial.participant} · {trial.mode}</span>
          {trial.paused
            ? <button className="primary" onClick={resume}>Resume</button>
            : <button onClick={pause} title="Pause the clock (breaks are not counted as work)">Pause</button>}
          <button onClick={end}>End trial</button>
        </>
      ) : !home && (
        <span className="badge free" title="Start a trial in the Study tab of a project to measure effort">Free labelling · not measured</span>
      )}
      {(trial || log.pending > 0 || log.lastError) && (
        <span className={`log-status ${log.lastError ? 'bad' : ''}`}
              title={log.lastError ? `Upload failing: ${log.lastError}. Events are kept and retried.`
                : 'Study log: every interaction is stored on this computer'}>
          {log.lastError ? 'study log: retrying' : log.pending ? `study log: ${log.pending} pending` : 'study log saved'}
        </span>
      )}
    </div>
  )
}

function PausedOverlay() {
  const trial = useTrial()
  if (!trial?.paused) return null
  return (
    <div className="paused-overlay">
      <div className="card">
        <h2>Paused</h2>
        <p className="muted">The clock is stopped. Nothing you do now is part of the trial.</p>
        <button className="primary" onClick={() => { logEvent('resume'); setPaused(false) }}>Resume</button>
      </div>
    </div>
  )
}

export default function App() {
  const hash = useHash()
  const project = hash.match(/^#\/project\/(\d+)/)
  const annotate = hash.match(/^#\/annotate\/(\d+)/)

  let page = <Projects />
  if (project) page = <ProjectView key={project[1]} projectId={Number(project[1])} />
  if (annotate) page = <Annotate key={annotate[1]} imageId={Number(annotate[1])} />

  return (
    <div className="app">
      <header className="topbar">
        <a {...linkProps('#/')} className="brand" title="All projects">
          <svg className="brand-mark" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 15.5C3.6 11 6 5.5 11.2 4.6c4.6-.8 8.6 2.4 8.4 6.9-.2 4.3-3.8 7.9-8.3 8-2.6.1-5-1.2-6.3-4z" /></svg><b>Contour</b><span>AI-assisted image annotation</span>
        </a>
        <TrialBar home={!project && !annotate} />
      </header>
      <main className={annotate ? 'main main-full' : 'main'}>{page}</main>
      <PausedOverlay />
    </div>
  )
}
