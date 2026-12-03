import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { PhaseTimeline } from '@/components/PhaseTimeline'
import { ProbabilityBars } from '@/components/ProbabilityBars'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Switch } from '@/components/ui/switch'
import { useRecognition } from '@/hooks/useRecognition'
import {
  type DemoConfig,
  type VideoSummary,
  deleteVideo,
  fetchConfig,
  fetchGroundTruth,
  fetchVideos,
  uploadVideo,
  videoUrl,
} from '@/lib/api'
import { formatSeconds } from '@/lib/time'

const SPEEDS = [1, 5, 20]
const BUDGET_MS = 1000

function describeDecoding(config: DemoConfig) {
  const { method, window_seconds, dwell_seconds, forward_only, hold_interruptions, strict_order } =
    config.decoding
  const parts = [method.replaceAll('_', ' ')]
  if (window_seconds !== null) parts.push(`${window_seconds} s window`)
  if (dwell_seconds !== null) parts.push(`${dwell_seconds} s dwell`)
  if (forward_only) parts.push('forward only')
  if (strict_order) parts.push('phases in strict order')
  if (hold_interruptions) parts.push('holds through camera interruptions')
  return parts.join(', ')
}

export default function App() {
  const [config, setConfig] = useState<DemoConfig | null>(null)
  const [videos, setVideos] = useState<VideoSummary[]>([])
  const [surgeryId, setSurgeryId] = useState<string | null>(null)
  const [loadedTruth, setLoadedTruth] = useState<{ id: string; labels: number[] } | null>(null)
  const [speed, setSpeed] = useState(1)
  const [playing, setPlaying] = useState(false)
  const [showGroundTruth, setShowGroundTruth] = useState(true)
  const [videoSecond, setVideoSecond] = useState(0)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [uploadProgress, setUploadProgress] = useState<number | null>(null)
  const [libraryError, setLibraryError] = useState<string | null>(null)
  const video = useRef<HTMLVideoElement>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const recognition = useRecognition()
  const { start, advance } = recognition

  useEffect(() => {
    Promise.all([fetchConfig(), fetchVideos()])
      .then(([loadedConfig, loadedVideos]) => {
        setConfig(loadedConfig)
        setVideos(loadedVideos)
        setSurgeryId(loadedVideos[0]?.id ?? null)
      })
      .catch((error: Error) => setLoadError(error.message))
  }, [])

  const surgery = videos.find((item) => item.id === surgeryId) ?? null
  const total = surgery?.frames ?? 1
  const hasGroundTruth = surgery?.has_ground_truth ?? false
  const groundTruth = hasGroundTruth && loadedTruth?.id === surgeryId ? loadedTruth.labels : []
  const testVideos = videos.filter((item) => item.kind === 'test')
  const uploadedVideos = videos.filter((item) => item.kind === 'upload')

  const onUpload = async (file: File) => {
    setLibraryError(null)
    setUploadProgress(0)
    try {
      const uploaded = await uploadVideo(file, setUploadProgress)
      setVideos(await fetchVideos())
      setSurgeryId(uploaded.id)
    } catch (error) {
      setLibraryError((error as Error).message)
    } finally {
      setUploadProgress(null)
      if (fileInput.current) fileInput.current.value = ''
    }
  }

  const onDelete = async () => {
    if (!surgery || surgery.kind !== 'upload') return
    if (!window.confirm(`Delete the uploaded video ${surgery.id}? This cannot be undone.`)) return
    setLibraryError(null)
    video.current?.pause()
    setPlaying(false)
    try {
      await deleteVideo(surgery.id)
      const remaining = await fetchVideos()
      setVideos(remaining)
      setSurgeryId(remaining.find((item) => item.kind === 'test')?.id ?? remaining[0]?.id ?? null)
    } catch (error) {
      setLibraryError((error as Error).message)
    }
  }

  const restart = useCallback(() => {
    if (!surgeryId) return
    video.current?.pause()
    if (video.current) video.current.currentTime = 0
    setPlaying(false)
    setVideoSecond(0)
    start(surgeryId)
  }, [surgeryId, start])

  useEffect(() => {
    if (!surgeryId || !hasGroundTruth) return
    fetchGroundTruth(surgeryId)
      .then((data) => setLoadedTruth({ id: surgeryId, labels: data.labels }))
      .catch((error: Error) => setLoadError(error.message))
  }, [surgeryId, hasGroundTruth])

  useEffect(() => {
    if (recognition.state === 'open') restart()
  }, [recognition.state, restart])

  useEffect(() => {
    if (video.current) video.current.playbackRate = speed
  }, [speed])

  useEffect(() => {
    if (!playing) return
    let frame = 0
    const tick = () => {
      const element = video.current
      if (element) {
        const second = Math.min(Math.floor(element.currentTime), total - 1)
        setVideoSecond(second)
        advance(second)
      }
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [playing, total, advance])

  const togglePlay = async () => {
    const element = video.current
    if (!element) return
    if (playing) {
      element.pause()
      setPlaying(false)
    } else {
      element.playbackRate = speed
      await element.play()
      setPlaying(true)
    }
  }

  const results = recognition.results
  const latest = results.at(-1) ?? null
  const predicted = useMemo(() => results.map((result) => result.phase_index), [results])
  const phases = config?.phases ?? []
  const currentPhase = latest ? phases[latest.phase_index] : null

  const secondsInPhase = useMemo(() => {
    if (!latest) return 0
    let count = 0
    for (let index = predicted.length - 1; index >= 0 && predicted[index] === latest.phase_index; index--) {
      count++
    }
    return count
  }, [predicted, latest])

  const meanLatency = useMemo(
    () => (results.length ? results.reduce((sum, result) => sum + result.latency_ms, 0) / results.length : 0),
    [results],
  )
  const behind = latest ? Math.max(0, videoSecond - latest.index) : videoSecond
  const budget = BUDGET_MS / speed
  const truthAtCursor = latest && hasGroundTruth ? groundTruth[latest.index] : undefined

  if (loadError) {
    return (
      <main className="mx-auto max-w-3xl p-8">
        <Card>
          <CardHeader>
            <CardTitle>Backend not reachable</CardTitle>
            <CardDescription>{loadError}</CardDescription>
          </CardHeader>
        </Card>
      </main>
    )
  }

  return (
    <main className="mx-auto flex max-w-7xl flex-col gap-4 p-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Online surgical phase recognition</h1>
          <p className="text-sm text-muted-foreground">
            Laparoscopic TEP inguinal hernia repair, one frame per second, past frames only
          </p>
        </div>
        <div className="flex items-center gap-2">
          {config && <Badge variant="secondary">{config.model}</Badge>}
          <Badge
            className={
              recognition.state === 'open'
                ? 'bg-green-600 text-white'
                : recognition.state === 'connecting'
                  ? 'bg-orange-200 text-orange-900'
                  : 'bg-red-600 text-white'
            }
          >
            {recognition.state}
          </Badge>
        </div>
      </header>

      {recognition.error && (
        <Card>
          <CardHeader>
            <CardTitle>Recognition error</CardTitle>
            <CardDescription>{recognition.error}</CardDescription>
          </CardHeader>
        </Card>
      )}

      <div className="grid gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardContent className="flex flex-col gap-3">
            <div className="overflow-hidden rounded-lg bg-black">
              {surgeryId && (
                <video
                  key={surgeryId}
                  ref={video}
                  src={videoUrl(surgeryId)}
                  className="aspect-video w-full"
                  muted
                  playsInline
                  preload="auto"
                  onEnded={() => setPlaying(false)}
                />
              )}
            </div>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Button onClick={togglePlay} disabled={recognition.state !== 'open' || recognition.finished}>
                  {playing ? 'Pause' : 'Play'}
                </Button>
                <Button variant="outline" onClick={restart} disabled={recognition.state !== 'open'}>
                  Restart
                </Button>
              </div>
              <div className="flex items-center gap-1">
                {SPEEDS.map((value) => (
                  <Button
                    key={value}
                    size="sm"
                    variant={speed === value ? 'default' : 'outline'}
                    onClick={() => setSpeed(value)}
                  >
                    {value}×
                  </Button>
                ))}
              </div>
              <div className="flex items-center gap-2">
                <select
                  aria-label="Video"
                  className="h-8 rounded-md border border-input bg-background px-2 text-sm"
                  value={surgeryId ?? ''}
                  onChange={(event) => setSurgeryId(event.target.value)}
                  disabled={uploadProgress !== null}
                >
                  <optgroup label="Test surgeries">
                    {testVideos.map((item) => (
                      <option key={item.id} value={item.id}>
                        {item.id}
                      </option>
                    ))}
                  </optgroup>
                  {uploadedVideos.length > 0 && (
                    <optgroup label="Uploaded videos">
                      {uploadedVideos.map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.id}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
                <input
                  ref={fileInput}
                  type="file"
                  accept=".mp4,.webm,video/mp4,video/webm"
                  className="hidden"
                  onChange={(event) => {
                    const file = event.target.files?.[0]
                    if (file) void onUpload(file)
                  }}
                />
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => fileInput.current?.click()}
                  disabled={uploadProgress !== null}
                >
                  Upload
                </Button>
                {surgery?.kind === 'upload' && (
                  <Button size="sm" variant="destructive" onClick={onDelete} disabled={uploadProgress !== null}>
                    Delete
                  </Button>
                )}
              </div>
            </div>
            {uploadProgress !== null && (
              <div className="flex items-center gap-2 text-xs text-muted-foreground">
                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                  <div className="h-full bg-primary transition-all" style={{ width: `${uploadProgress * 100}%` }} />
                </div>
                {uploadProgress < 1 ? `Uploading ${(uploadProgress * 100).toFixed(0)}%` : 'Checking video'}
              </div>
            )}
            {libraryError && <div className="text-xs text-destructive">{libraryError}</div>}
          </CardContent>
        </Card>

        <div className="flex flex-col gap-4">
          <Card>
            <CardHeader>
              <CardDescription>Current phase</CardDescription>
              <CardTitle className="flex items-center gap-2 text-2xl">
                <span
                  className="inline-block size-3 rounded-full"
                  style={{ backgroundColor: currentPhase?.color ?? 'var(--muted)' }}
                />
                {latest?.warming_up ? 'Warming up' : (currentPhase?.name ?? 'Waiting for video')}
              </CardTitle>
            </CardHeader>
            <CardContent className="grid grid-cols-3 gap-2 text-sm">
              <div>
                <div className="text-muted-foreground">Confidence</div>
                <div className="tabular-nums font-medium">
                  {latest ? `${(latest.smoothed[latest.phase_index] * 100).toFixed(0)}%` : '–'}
                </div>
              </div>
              <div>
                <div className="text-muted-foreground">In phase</div>
                <div className="tabular-nums font-medium">{formatSeconds(secondsInPhase)}</div>
              </div>
              <div>
                <div className="text-muted-foreground">Elapsed</div>
                <div className="tabular-nums font-medium">
                  {formatSeconds(latest ? latest.index + 1 : 0)} / {formatSeconds(total)}
                </div>
              </div>
              {latest?.interrupted && (
                <div className="col-span-3 text-xs font-medium text-amber-600">
                  Camera interrupted, holding {currentPhase?.name}
                </div>
              )}
              {showGroundTruth && truthAtCursor !== undefined && (
                <div className="col-span-3 text-xs text-muted-foreground">
                  Ground truth: {phases[truthAtCursor]?.name}
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardDescription>Phase probabilities (after online smoothing)</CardDescription>
            </CardHeader>
            <CardContent>
              <ProbabilityBars
                phases={phases}
                probabilities={latest?.smoothed ?? null}
                current={latest?.phase_index ?? null}
              />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardDescription>Inference time per frame</CardDescription>
            </CardHeader>
            <CardContent className="grid grid-cols-3 gap-2 text-sm">
              <div>
                <div className="text-muted-foreground">Last</div>
                <div className="tabular-nums font-medium">{latest ? `${latest.latency_ms.toFixed(0)} ms` : '–'}</div>
              </div>
              <div>
                <div className="text-muted-foreground">Mean</div>
                <div className="tabular-nums font-medium">{results.length ? `${meanLatency.toFixed(0)} ms` : '–'}</div>
              </div>
              <div>
                <div className="text-muted-foreground">Budget at {speed}×</div>
                <div
                  className={`tabular-nums font-medium ${meanLatency > budget ? 'text-destructive' : ''}`}
                >
                  {budget.toFixed(0)} ms
                </div>
              </div>
              <div className="col-span-3 text-xs text-muted-foreground">
                {behind > 1 ? `Model is ${behind} s behind the video` : 'Keeping up with the video'}
              </div>
            </CardContent>
          </Card>
        </div>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Phase progression</CardTitle>
          {hasGroundTruth && (
            <CardDescription className="flex items-center gap-2">
              <Switch checked={showGroundTruth} onCheckedChange={(checked) => setShowGroundTruth(checked)} />
              Show ground truth
            </CardDescription>
          )}
        </CardHeader>
        <CardContent className="flex flex-col gap-2">
          <PhaseTimeline label="Predicted" labels={predicted} total={total} phases={phases} cursor={videoSecond} />
          {hasGroundTruth && showGroundTruth && (
            <PhaseTimeline label="Ground truth" labels={groundTruth} total={total} phases={phases} cursor={videoSecond} />
          )}
          <div className="mt-2 flex flex-wrap gap-3 text-xs text-muted-foreground">
            {phases.map((phase) => (
              <span key={phase.id} className="flex items-center gap-1.5">
                <span className="inline-block size-2.5 rounded-sm" style={{ backgroundColor: phase.color }} />
                {phase.name}
              </span>
            ))}
          </div>
        </CardContent>
      </Card>

      {config && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Model</CardTitle>
          </CardHeader>
          <CardContent className="grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <div className="text-muted-foreground">Encoder</div>
              <div>
                {config.model} ({config.clip_length === 1 ? 'single frame' : `${config.clip_length}-frame clips`})
              </div>
            </div>
            <div>
              <div className="text-muted-foreground">Head</div>
              <div>
                {config.source === 'sequence_head' ? `Causal TCN ${config.variant}` : `Frame head ${config.variant}`},{' '}
                {config.seeds.length}-seed ensemble
              </div>
            </div>
            <div>
              <div className="text-muted-foreground">Decoding</div>
              <div>{describeDecoding(config)}</div>
            </div>
            <div>
              <div className="text-muted-foreground">Selection macro F1 (leave-one-out, train split)</div>
              <div className="tabular-nums">{config.selection_f1_macro.toFixed(3)}</div>
            </div>
            <div className="sm:col-span-2 lg:col-span-4 text-xs text-muted-foreground">
              Trained on {config.train_surgeries.join(', ')} (validation {config.val_surgery}). Test surgeries{' '}
              {config.test_surgeries.join(', ')} were never used for training or configuration selection.
            </div>
          </CardContent>
        </Card>
      )}
    </main>
  )
}
