'use client'

import { useEffect, useState } from 'react'
import { useTranslations } from 'next-intl'
import { apiFetch } from '@/lib/api'
import { useAuthStore } from '@/store/auth'

export function AudioSpeedSection({ title }: { title?: string } = {}) {
  const t = useTranslations('settings')
  const user = useAuthStore((s) => s.user)
  const sessionVersion = useAuthStore((s) => s.sessionVersion)
  const userId = user?.id
  const savedSpeed = user?.tts_speed

  const [speed, setSpeed] = useState<number>(1.0)
  const [saving, setSaving] = useState(false)
  const [message, setMessage] = useState<{ type: 'ok' | 'err'; text: string } | null>(null)

  useEffect(() => {
    setSpeed(typeof savedSpeed === 'number' ? savedSpeed : 1.0)
  }, [sessionVersion, userId, savedSpeed])

  async function handleSave() {
    if (!user || saving) return
    setSaving(true)
    setMessage(null)
    try {
      const res = await apiFetch('/api/auth/me', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tts_speed: speed }),
      })
      if (!res.ok) throw new Error(t('saveFailed'))
      const updated = await res.json()
      const current = useAuthStore.getState()
      if (current.user?.id !== user.id) return
      useAuthStore.setState({
        user: {
          ...current.user,
          tts_speed: typeof updated.tts_speed === 'number' ? updated.tts_speed : speed,
        },
      })
      setMessage({ type: 'ok', text: t('audioSpeedSaved') })
    } catch {
      setMessage({ type: 'err', text: t('saveFailed') })
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="border-fl-border bg-fl-surface border p-6">
      <div className="border-fl-border mb-5 flex items-center gap-2 border-b pb-4">
        <span className="text-fl-label text-fl-muted-2">●</span>
        <span className="text-fl-label text-fl-muted-2 font-mono tracking-widest uppercase">
          {title ?? t('cardAudioSpeed')}
        </span>
      </div>

      <fieldset disabled={saving}>
        <legend className="text-fl-muted-2 mb-2 text-sm">
          {t('audioSpeed')}: {speed.toFixed(2)}x
        </legend>
        <input
          type="range"
          min={0.5}
          max={1.5}
          step={0.05}
          value={speed}
          onChange={(e) => setSpeed(Number(e.target.value))}
          className="accent-fl-accent w-full"
          aria-label={t('audioSpeed')}
        />
        <p className="text-fl-hint text-fl-muted-4 mt-2 font-mono">{t('audioSpeedHint')}</p>
      </fieldset>

      {message && (
        <div
          className={`border mt-4 px-4 py-3 font-mono text-xs ${message.type === 'ok' ? 'border-fl-border text-fl-muted-1' : 'border-fl-error/40 text-fl-error'}`}
        >
          {message.type === 'ok' ? '✓ ' : '✕ '}
          {message.text}
        </div>
      )}

      <button onClick={() => void handleSave()} disabled={saving} className="fl-btn-primary mt-4 w-full">
        {saving ? t('saving') : t('saveAudioSpeed')}
      </button>
    </div>
  )
}
