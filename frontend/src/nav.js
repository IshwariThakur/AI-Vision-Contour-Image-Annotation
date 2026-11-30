// Every in-app navigation goes through navigate(), so a page with unsaved work
// (the annotation editor) can save first, or keep the user where they are
// when saving fails.

let guard = null

export function setNavigationGuard(fn) {
  guard = fn
  return () => { if (guard === fn) guard = null }
}

export async function navigate(hash) {
  if (window.location.hash === hash) return true
  if (guard) {
    const ok = await guard()
    if (!ok) return false
  }
  window.location.hash = hash
  return true
}

// Ask the current page to save before something else changes (e.g. ending a trial)
export async function runGuard() {
  return guard ? guard() : true
}

// <a href="#/..."> that respects the guard
export function linkProps(hash) {
  return {
    href: hash,
    onClick: (e) => {
      if (e.ctrlKey || e.metaKey || e.shiftKey || e.button !== 0) return
      e.preventDefault()
      navigate(hash)
    },
  }
}
