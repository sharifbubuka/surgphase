export type Phase = {
  id: string
  name: string
  color: string
}

export type DemoConfig = {
  model: string
  preprocessor: string
  clip_length: number
  source: string
  variant: string
  seeds: number[]
  decoding: {
    method: string
    window_seconds: number | null
    dwell_seconds: number | null
    forward_only: boolean
    hold_interruptions: boolean
    strict_order: boolean
  }
  fps: number
  selection_f1_macro: number
  train_surgeries: string[]
  val_surgery: string
  test_surgeries: string[]
  phases: Phase[]
}

export type SurgerySummary = {
  id: string
  frames: number
  fps: number
}

export type Recognition = {
  type: 'recognition'
  index: number
  phase_index: number
  probabilities: number[]
  smoothed: number[]
  warming_up: boolean
  interrupted: boolean
  latency_ms: number
}

export type ServerMessage =
  | Recognition
  | { type: 'started'; surgery: string; frames: number }
  | { type: 'finished' }
  | { type: 'error'; message: string }

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(path)
  if (!response.ok) {
    throw new Error(`${path}: ${response.status} ${await response.text()}`)
  }
  return (await response.json()) as T
}

export const fetchConfig = () => getJson<DemoConfig>('/api/config')

export const fetchSurgeries = () => getJson<SurgerySummary[]>('/api/surgeries')

export const fetchGroundTruth = (surgeryId: string) =>
  getJson<{ surgery_id: string; labels: number[] }>(`/api/surgeries/${surgeryId}/ground-truth`)

export const videoUrl = (surgeryId: string) => `/api/videos/${surgeryId}`

export const recognitionSocketUrl = () => {
  const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${protocol}://${window.location.host}/api/recognize`
}
