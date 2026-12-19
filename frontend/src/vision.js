import { useEffect, useRef, useState } from 'react'
import sample from './sample.json'
import model from './model.json'

const API = (
  import.meta.env.VITE_API_URL ||
  (import.meta.env.DEV ? 'http://127.0.0.1:8000' : 'https://smartsight.onrender.com')
).replace(/\/+$/, '')

const example = { name: 'Pacific coast', url: '/coast.webp', ...sample }
export const percent = (value) => Math.round(value * 100) + '%'
export const title = (name) => name[0].toUpperCase() + name.slice(1)
export const colors = [
  'rgb(162 244 255)',
  'rgb(255 192 125)',
  'rgb(205 255 121)',
  'rgb(225 181 255)',
  'rgb(255 170 190)',
  'rgb(255 231 113)',
]

export function rect({ bbox: [y1, x1, y2, x2] }, { image_width: w, image_height: h }) {
  return [x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h].map(Math.round)
}

function pixels(image) {
  const size = model.input
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = size
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = 'rgb(114 114 114)'
  ctx.fillRect(0, 0, size, size)
  const scale = size / Math.max(image.naturalWidth, image.naturalHeight)
  const width = Math.max(1, Math.floor(image.naturalWidth * scale))
  const height = Math.max(1, Math.floor(image.naturalHeight * scale))
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(image, 0, 0, width, height)
  return { width, height, pixels: ctx.getImageData(0, 0, size, size).data }
}

async function remote(file, signal) {
  const form = new FormData()
  form.append('file', file)
  form.append('confidence_threshold', '0.1')
  const response = await fetch(API + '/detect', { method: 'POST', body: form, signal })
  if (!response.ok) throw Error('Server could not analyze the photo. Try on-device detection.')
  return response.json()
}

export function useVision() {
  const [photo, setPhoto] = useState(example)
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const [engine, setEngine] = useState('device')
  const worker = useRef()
  const active = useRef(0)
  const controller = useRef()

  function stop() {
    active.current++
    controller.current?.abort()
    clearTimeout(controller.current?.timer)
    worker.current?.terminate()
    worker.current = null
    setStatus('')
  }

  useEffect(
    () => () => {
      active.current++
      worker.current?.terminate()
      controller.current?.abort()
      clearTimeout(controller.current?.timer)
    },
    [],
  )
  useEffect(
    () => () => {
      if (photo.file) URL.revokeObjectURL(photo.url)
    },
    [photo.url],
  )

  async function analyze(file, target = engine) {
    if (!file) return
    setError('')
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      return setError('Choose a JPEG, PNG or WebP photo.')
    }
    if (file.size > 10 * 1024 * 1024) return setError('Choose a photo under 10 MB.')
    if (status) stop()
    const id = ++active.current
    const url = URL.createObjectURL(file)
    const img = new Image()
    img.src = url
    setStatus('Reading image…')
    try {
      await img.decode()
    } catch {
      URL.revokeObjectURL(url)
      if (active.current === id) {
        setStatus('')
        setError('Couldn’t read the photo. Try a different image.')
      }
      return
    }
    if (id !== active.current || img.naturalWidth * img.naturalHeight > 16000000) {
      URL.revokeObjectURL(url)
      if (id === active.current) {
        setStatus('')
        setError('Choose a photo up to 16 megapixels.')
      }
      return
    }
    const next = {
      name: file.name,
      file,
      url,
      image_width: img.naturalWidth,
      image_height: img.naturalHeight,
      detections: [],
    }
    setPhoto(next)
    const ctrl = new AbortController()
    controller.current = ctrl
    function finish({ detections, error }) {
      if (id !== active.current) return
      clearTimeout(ctrl.timer)
      if (error) {
        setError(error)
        stop()
      } else {
        setPhoto({ ...next, detections })
        setStatus('')
      }
    }
    ctrl.timer = setTimeout(
      () => finish({ error: 'Detection timed out. Retry or change processing mode.' }),
      120000,
    )
    try {
      if (target === 'server') {
        setStatus('Analyzing on Render… The first request may take a minute.')
        finish(await remote(file, ctrl.signal))
      } else {
        worker.current ??= new Worker(new URL('./detect.worker.js', import.meta.url), { type: 'module' })
        worker.current.onerror = () =>
          finish({ error: 'Local analysis failed. Retry or choose server processing.' })
        worker.current.onmessage = ({ data }) => {
          if (id !== active.current || data.id !== id) return
          if (data.status) setStatus(data.status)
          else finish(data)
        }
        const buffer = pixels(img)
        worker.current.postMessage({ id, ...buffer }, [buffer.pixels.buffer])
      }
    } catch {
      finish({ error: 'Couldn’t run detection. Try again or change processing mode.' })
    }
  }

  function reset() {
    stop()
    setPhoto(example)
    setError('')
  }
  return { photo, engine, setEngine, status, error, setError, analyze, reset, stop }
}

export async function download(photo, items, format) {
  const { image_width, image_height } = photo
  let blob
  if (format === 'json') {
    const detections = items.map(({ color, index, ...d }) => d)
    blob = new Blob(
      [JSON.stringify({ model: model.model, image_width, image_height, detections }, null, 2)],
      { type: 'application/json' },
    )
  } else {
    const img = new Image()
    img.src = photo.url
    await img.decode()
    const canvas = document.createElement('canvas')
    canvas.width = image_width
    canvas.height = image_height
    const ctx = canvas.getContext('2d')
    ctx.drawImage(img, 0, 0)
    const font = Math.max(12, Math.round(Math.max(image_width, image_height) / 68))
    ctx.lineWidth = Math.max(2, font / 6)
    ctx.font = '600 ' + font + 'px sans-serif'
    for (const d of items) {
      const [x, y, w, h] = rect(d, photo)
      const text = title(d.class_name) + ' ' + percent(d.confidence)
      const tw = ctx.measureText(text).width + font
      const tx = Math.max(0, Math.min(x, image_width - tw)),
        ty = Math.max(0, y - font * 1.6)
      ctx.strokeStyle = ctx.fillStyle = d.color
      ctx.strokeRect(x, y, w, h)
      ctx.fillRect(tx, ty, tw, font * 1.6)
      ctx.fillStyle = 'black'
      ctx.fillText(text, tx + font / 2, ty + font * 1.15)
    }
    blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'))
  }
  const a = document.createElement('a')
  a.download = photo.name.replace(/\.[^.]+$/, '') + '-smartsight.' + format
  a.href = URL.createObjectURL(blob)
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 10000)
}
