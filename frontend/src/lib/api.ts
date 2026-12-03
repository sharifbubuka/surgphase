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

export type VideoSummary = {
  id: string
  kind: 'test' | 'upload'
  frames: number
  fps: number
  has_ground_truth: boolean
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

export const fetchVideos = () => getJson<VideoSummary[]>('/api/videos')

export const fetchGroundTruth = (videoId: string) =>
  getJson<{ surgery_id: string; labels: number[] }>(`/api/videos/${videoId}/ground-truth`)

export const videoUrl = (videoId: string) => `/api/videos/${videoId}`

export const uploadVideo = (file: File, onProgress: (fraction: number) => void) =>
  new Promise<VideoSummary>((resolve, reject) => {
    const request = new XMLHttpRequest()
    request.open('POST', `/api/uploads?name=${encodeURIComponent(file.name)}`)
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total)
    }
    request.onload = () => {
      if (request.status === 201) {
        resolve(JSON.parse(request.responseText) as VideoSummary)
        return
      }
      let message = `upload failed: ${request.status}`
      try {
        message = (JSON.parse(request.responseText) as { detail: string }).detail
      } catch {
        message = request.responseText || message
      }
      reject(new Error(message))
    }
    request.onerror = () => reject(new Error('upload failed: backend not reachable'))
    request.send(file)
  })

export async function deleteVideo(videoId: string) {
  const response = await fetch(`/api/uploads/${videoId}`, { method: 'DELETE' })
  if (!response.ok) {
    throw new Error(`delete failed: ${response.status} ${await response.text()}`)
  }
}

export const recognitionSocketUrl = () => {
  const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${protocol}://${window.location.host}/api/recognize`
}
