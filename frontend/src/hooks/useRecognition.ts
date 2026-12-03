import { useCallback, useEffect, useRef, useState } from 'react'

import { type Recognition, type ServerMessage, recognitionSocketUrl } from '@/lib/api'

export type ConnectionState = 'connecting' | 'open' | 'closed' | 'error'

export function useRecognition() {
  const socket = useRef<WebSocket | null>(null)
  const lastRequested = useRef(-1)
  const [state, setState] = useState<ConnectionState>('connecting')
  const [error, setError] = useState<string | null>(null)
  const [results, setResults] = useState<Recognition[]>([])
  const [finished, setFinished] = useState(false)

  useEffect(() => {
    const ws = new WebSocket(recognitionSocketUrl())
    socket.current = ws
    const isCurrent = () => socket.current === ws
    ws.onopen = () => isCurrent() && setState('open')
    ws.onclose = () => isCurrent() && setState((current) => (current === 'error' ? current : 'closed'))
    ws.onerror = () => isCurrent() && setState('error')
    ws.onmessage = (event) => {
      if (!isCurrent()) return
      const message = JSON.parse(event.data) as ServerMessage
      if (message.type === 'recognition') {
        setResults((previous) => [...previous, message])
      } else if (message.type === 'finished') {
        setFinished(true)
      } else if (message.type === 'error') {
        setError(message.message)
      }
    }
    return () => ws.close()
  }, [])

  const send = (message: object) => {
    if (socket.current?.readyState === WebSocket.OPEN) {
      socket.current.send(JSON.stringify(message))
    }
  }

  const start = useCallback((surgeryId: string) => {
    lastRequested.current = -1
    setResults([])
    setFinished(false)
    setError(null)
    send({ type: 'start', surgery: surgeryId })
  }, [])

  const advance = useCallback((until: number) => {
    if (until > lastRequested.current) {
      lastRequested.current = until
      send({ type: 'advance', until })
    }
  }, [])

  return { state, error, results, finished, start, advance }
}
