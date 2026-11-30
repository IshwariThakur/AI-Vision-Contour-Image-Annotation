import { useEffect, useState } from 'react'
import { getTrial, subscribeTrial } from './trial.js'

export function useTrial() {
  const [trial, setTrial] = useState(getTrial())
  useEffect(() => subscribeTrial(setTrial), [])
  return trial
}
