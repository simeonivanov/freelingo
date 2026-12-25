'use client'

import { useEffect, useEffectEvent, useRef, useState } from 'react'
import { useTranslations } from 'next-intl'
import { apiFetch } from '@/lib/api'
import { float32ToWav } from '@/lib/audio'

interface VoiceRecorderProps {
  studyPlanId: number
  onTranscription: (text: string) => void | Promise<void>
  maxSeconds?: number
  disabled?: boolean
  className?: string
  onBusyChange?: (busy: boolean) => void
  /** Local patch: fired when recording actually starts (clear stale results). */
  onRecordStart?: () => void
}

type RecorderState =
  'idle' | 'requesting' | 'recording' | 'transcribing' | 'error'

interface RecordingContext {
  studyPlanId: number
  onTranscription: VoiceRecorderProps['onTranscription']
}

export function VoiceRecorder({
  studyPlanId,
  onTranscription,
  maxSeconds = 5,
  disabled = false,
  className = '',
  onBusyChange,
  onRecordStart,
}: VoiceRecorderProps) {
  const [state, setState] = useState<RecorderState>('idle')
  // TEMP diagnostic (phone debugging): surfaces capture mode + real error.
  const [debugMsg, setDebugMsg] = useState<string>('')
  const streamRef = useRef<MediaStream | null>(null)
  const audioCtxRef = useRef<AudioContext | null>(null)
  const chunksRef = useRef<Float32Array[]>([])
  const processorRef = useRef<ScriptProcessorNode | null>(null)
  const mediaRecRef = useRef<MediaRecorder | null>(null)
  const mediaChunksRef = useRef<Blob[]>([])
  const autoStopRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const errorResetRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const requestAbortRef = useRef<AbortController | null>(null)
  const recordingContextRef = useRef<RecordingContext | null>(null)
  const mountedRef = useRef(true)
  const t = useTranslations('voiceRecorder')
  const tCommon = useTranslations('common')
  const notifyBusy = useEffectEvent((busy: boolean) => onBusyChange?.(busy))
  const busy =
    state === 'requesting' || state === 'recording' || state === 'transcribing'

  useEffect(() => {
    notifyBusy(busy)
    return () => notifyBusy(false)
  }, [busy])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      if (autoStopRef.current) clearTimeout(autoStopRef.current)
      if (errorResetRef.current) clearTimeout(errorResetRef.current)
      processorRef.current?.disconnect()
      processorRef.current = null
      if (mediaRecRef.current?.state !== 'inactive') {
        try {
          mediaRecRef.current?.stop()
        } catch {
          // recorder already stopped
        }
      }
      mediaRecRef.current = null
      void audioCtxRef.current?.close()
      audioCtxRef.current = null
      streamRef.current?.getTracks().forEach((track) => track.stop())
      streamRef.current = null
      recordingContextRef.current = null
      requestAbortRef.current?.abort()
      requestAbortRef.current = null
    }
  }, [])

  function cleanupAudio() {
    if (autoStopRef.current) {
      clearTimeout(autoStopRef.current)
      autoStopRef.current = null
    }
    processorRef.current?.disconnect()
    processorRef.current = null
    void audioCtxRef.current?.close()
    audioCtxRef.current = null
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
  }

  function showError(detail?: string) {
    if (!mountedRef.current) return
    if (detail) setDebugMsg(detail)
    setState('error')
    if (errorResetRef.current) clearTimeout(errorResetRef.current)
    errorResetRef.current = setTimeout(() => {
      if (mountedRef.current) setState('idle')
      errorResetRef.current = null
    }, 2000)
  }

  function resampleLinear(
    combined: Float32Array,
    inputRate: number,
    outputRate: number
  ): Float32Array {
    const outLen = Math.ceil((combined.length * outputRate) / inputRate)
    const resampled = new Float32Array(outLen)
    const ratio = inputRate / outputRate
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio
      const idx = Math.floor(pos)
      const frac = pos - idx
      const a = combined[idx] ?? 0
      const b = combined[Math.min(idx + 1, combined.length - 1)] ?? a
      resampled[i] = a + (b - a) * frac
    }
    return resampled
  }

  async function processAndSend(
    inputRate: number,
    context: RecordingContext,
    mediaBlob: Blob | null
  ) {
    let controller: AbortController | null = null
    try {
      const chunks = chunksRef.current
      chunksRef.current = []

      // MediaRecorder fallback: WebAudio capture depends on the context
      // running (Firefox Android starts it suspended); MediaRecorder does
      // not, so prefer its blob when WebAudio captured nothing.
      if (mediaBlob && mediaBlob.size > 0) {
        if (!mountedRef.current) return
        setState('transcribing')
        setDebugMsg(
          `uploading MediaRecorder blob ${mediaBlob.size}B type=${mediaBlob.type || 'audio/webm'}`
        )
        const formData = new FormData()
        formData.append('audio', mediaBlob, 'recording.webm')
        formData.append('study_plan_id', String(context.studyPlanId))
        controller = new AbortController()
        requestAbortRef.current = controller
        const res = await apiFetch('/api/stt', {
          method: 'POST',
          body: formData,
          signal: controller.signal,
        })
        if (!res.ok) throw new Error(`STT error ${res.status}`)
        const { text } = (await res.json()) as { text: string }
        if (!mountedRef.current) return
        await context.onTranscription(text)
        if (mountedRef.current) setState('idle')
        return
      }

      if (chunks.length === 0) {
        showError(
          `no audio captured (chunks=0 rate=${inputRate} media=${mediaBlob ? mediaBlob.size : 'none'})`
        )
        return
      }
      setDebugMsg(
        `captured chunks=${chunks.length} rate=${inputRate} ctx=${audioCtxRef.current?.state ?? 'gone'}`
      )

      if (!mountedRef.current) return
      setState('transcribing')

      const totalLength = chunks.reduce((sum, c) => sum + c.length, 0)
      const combined = new Float32Array(totalLength)
      let offset = 0
      for (const chunk of chunks) {
        combined.set(chunk, offset)
        offset += chunk.length
      }

      let samples: Float32Array<ArrayBufferLike> = combined
      if (inputRate !== 16000) {
        try {
          const offlineCtx = new OfflineAudioContext(
            1,
            Math.ceil((combined.length * 16000) / inputRate),
            16000
          )
          const buffer = offlineCtx.createBuffer(1, combined.length, inputRate)
          buffer.getChannelData(0).set(combined)
          const source = offlineCtx.createBufferSource()
          source.buffer = buffer
          source.connect(offlineCtx.destination)
          source.start(0)
          const rendered = await offlineCtx.startRendering()
          samples = rendered.getChannelData(0)
        } catch (resampleErr) {
          // Firefox Android can reject OfflineAudioContext rendering;
          // fall back to linear-interpolation resampling so upload proceeds.
          samples = resampleLinear(combined, inputRate, 16000)
          setDebugMsg(
            `resample fallback used (${resampleErr instanceof Error ? resampleErr.name : 'err'})`
          )
        }
      }

      if (!mountedRef.current) return
      const wav = float32ToWav(samples, 16000)
      const formData = new FormData()
      formData.append(
        'audio',
        new Blob([wav], { type: 'audio/wav' }),
        'recording.wav'
      )
      formData.append('study_plan_id', String(context.studyPlanId))

      controller = new AbortController()
      requestAbortRef.current = controller
      const res = await apiFetch('/api/stt', {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      })
      if (!res.ok) throw new Error(`STT error ${res.status}`)
      const { text } = (await res.json()) as { text: string }
      if (!mountedRef.current) return
      await context.onTranscription(text)
      if (mountedRef.current) setState('idle')
    } catch (err) {
      showError(
        err instanceof Error ? `${err.name}: ${err.message}` : 'unknown STT error'
      )
    } finally {
      if (requestAbortRef.current === controller) {
        requestAbortRef.current = null
      }
    }
  }

  function stopRecording() {
    const context = recordingContextRef.current
    if (!context) return
    recordingContextRef.current = null
    if (!streamRef.current) {
      chunksRef.current = []
      mediaChunksRef.current = []
      if (mountedRef.current) setState('idle')
      return
    }
    const sampleRate = audioCtxRef.current?.sampleRate || 48000
    const recorder = mediaRecRef.current
    mediaRecRef.current = null
    // Do NOT clear mediaChunksRef here: ondataavailable events (incl. the
    // final flush on stop) still append to it. Clearing only happens in
    // onstop, after the blob is assembled.
    if (recorder && recorder.state !== 'inactive') {
      // MediaRecorder delivers its final blob via ondataavailable/onstop;
      // route through the same upload path once stopped.
      recorder.onstop = () => {
        const blob = new Blob(mediaChunksRef.current, {
          type: recorder.mimeType || 'audio/webm',
        })
        mediaChunksRef.current = []
        cleanupAudio()
        void processAndSend(sampleRate, context, blob)
      }
      try {
        recorder.requestData()
        recorder.pause()
        recorder.resume()
        recorder.stop()
      } catch {
        cleanupAudio()
        void processAndSend(sampleRate, context, null)
      }
      return
    }
    cleanupAudio()
    void processAndSend(sampleRate, context, null)
  }

  async function startRecording() {
    const context = { studyPlanId, onTranscription }
    recordingContextRef.current = context
    chunksRef.current = []
    mediaChunksRef.current = []
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      })
      if (!mountedRef.current || recordingContextRef.current !== context) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
      streamRef.current = stream

      // WebAudio path (preferred when the context runs). The context is
      // created/resumed here, after the permission prompt, so on Firefox
      // Android it may stay suspended; MediaRecorder below covers that.
      let audioCtx: AudioContext | null = null
      try {
        audioCtx = new AudioContext()
        audioCtxRef.current = audioCtx
        if (audioCtx.state !== 'running') {
          void audioCtx.resume().catch(() => {})
        }
        const source = audioCtx.createMediaStreamSource(stream)
        const processor = audioCtx.createScriptProcessor(4096, 1, 1)
        processorRef.current = processor
        processor.onaudioprocess = (e) => {
          const input = e.inputBuffer.getChannelData(0)
          chunksRef.current.push(new Float32Array(input))
        }
        source.connect(processor)
        const silentGain = audioCtx.createGain()
        silentGain.gain.value = 0
        processor.connect(silentGain)
        silentGain.connect(audioCtx.destination)
      } catch {
        audioCtx = null
      }

      // MediaRecorder path: independent of AudioContext state. Firefox
      // Android records Opus/WebM here, which the Whisper service decodes.
      if (typeof MediaRecorder !== 'undefined') {
        try {
          const recorder = new MediaRecorder(stream)
          mediaRecRef.current = recorder
          recorder.ondataavailable = (e) => {
            if (e.data && e.data.size > 0) mediaChunksRef.current.push(e.data)
          }
          recorder.start(250)
        } catch {
          mediaRecRef.current = null
        }
      }

      setState('recording')
      onRecordStart?.()

      autoStopRef.current = setTimeout(() => {
        stopRecording()
      }, maxSeconds * 1000)
    } catch {
      const isCurrentRecording = recordingContextRef.current === context
      if (isCurrentRecording) {
        recordingContextRef.current = null
        cleanupAudio()
        showError()
      }
    }
  }

  async function handleClick() {
    if (state === 'requesting' || state === 'recording') {
      stopRecording()
      return
    }

    if (disabled || state !== 'idle') return

    // Create + resume the AudioContext *synchronously in the tap gesture*,
    // before getUserMedia's permission prompt. Creating it after the async
    // prompt loses the gesture on Firefox Android and it stays suspended.
    try {
      if (!audioCtxRef.current) {
        audioCtxRef.current = new (window.AudioContext ||
          (window as unknown as { webkitAudioContext: typeof AudioContext })
            .webkitAudioContext)()
      }
      if (audioCtxRef.current.state !== 'running') {
        void audioCtxRef.current.resume().catch(() => {})
      }
    } catch {
      // MediaRecorder fallback in startRecording still covers capture.
    }

    setState('requesting')
    await startRecording()
  }

  const label = {
    idle: t('record'),
    requesting: `${tCommon('loading')} ${tCommon('cancel')}`,
    recording: t('stop'),
    transcribing: t('processing'),
    error: t('error'),
  }[state]
  const icon = {
    idle: '●',
    requesting: '◌',
    recording: '■',
    transcribing: '◌',
    error: '✕',
  }[state]
  const activeColor =
    state === 'recording' || state === 'error'
      ? 'border-fl-error-fg text-fl-error-fg'
      : ''

  return (
    <span className="inline-flex flex-col items-start gap-1">
      <button
        type="button"
        onClick={handleClick}
        disabled={
          (disabled && state === 'idle') ||
          state === 'transcribing' ||
          state === 'error'
        }
        aria-busy={state === 'requesting' || state === 'transcribing'}
        aria-label={
          state === 'recording'
            ? t('ariaStop')
            : state === 'idle'
              ? t('ariaRecord')
              : label
        }
        className={`fl-btn-secondary fl-btn-compact ${activeColor} ${className}`}
      >
        <span aria-hidden="true">{icon}</span> {label}
      </button>
      {debugMsg && (
        <span className="text-fl-error-fg max-w-56 text-xs break-all">{debugMsg}</span>
      )}
    </span>
  )
}
