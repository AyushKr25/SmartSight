import { useEffect, useRef, useState } from 'react'
import { props } from '@stylexjs/stylex'
import { HStack, VStack } from '@astryxdesign/core/Layout'
import { IconButton } from '@astryxdesign/core/IconButton'
import { Camera, X, Monitor, Cloud, FileJson, ImageDown, Check } from 'lucide-react'
import { s } from './styles'
import { download } from './vision'
import model from './model.json'

export function Tool({ name, icon: Icon, ...rest }) {
  return (
    <IconButton
      label={name}
      title={name}
      icon={<Icon size={18} strokeWidth={1.7} />}
      variant="ghost"
      {...rest}
    />
  )
}

function CameraInput({ onCapture }) {
  const ref = useRef()
  const [error, setError] = useState('')
  const [ready, setReady] = useState(false)
  useEffect(() => {
    let live = true,
      stream
    async function start() {
      try {
        if (!navigator.mediaDevices?.getUserMedia) throw Error()
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment', width: { ideal: 1920 } },
          audio: false,
        })
        if (!live) stream.getTracks().forEach((t) => t.stop())
        else ref.current.srcObject = stream
      } catch {
        if (live) setError('Camera unavailable. Check browser permissions, or upload a photo instead.')
      }
    }
    start()
    return () => {
      live = false
      stream?.getTracks().forEach((t) => t.stop())
    }
  }, [])
  function capture() {
    const { videoWidth, videoHeight } = ref.current
    const canvas = document.createElement('canvas')
    canvas.width = videoWidth
    canvas.height = videoHeight
    canvas.getContext('2d').drawImage(ref.current, 0, 0)
    canvas.toBlob(
      (blob) => {
        if (blob && ref.current) onCapture(new File([blob], 'Camera.jpg', { type: 'image/jpeg' }))
      },
      'image/jpeg',
      0.94,
    )
  }
  return error ? (
    <p role="alert">{error}</p>
  ) : (
    <>
      <video ref={ref} muted playsInline autoPlay onPlaying={() => setReady(true)} {...props(s.video)} />
      <button {...props(s.action, s.cta)} disabled={!ready} onClick={capture}>
        <Camera size={18} />
        {ready ? 'Take photo' : 'Waiting for camera…'}
      </button>
    </>
  )
}

const titles = {
  camera: 'Camera',
  export: 'Export results',
  help: 'Using SmartSight',
  engine: 'Processing mode',
}
export function Dialog({ mode, close, vision, items, onFile }) {
  const dialog = useRef()
  const [error, setError] = useState('')
  useEffect(() => {
    const el = dialog.current
    el.showModal()
    return () => el.close()
  }, [])
  async function save(format) {
    try {
      await download(vision.photo, items, format)
      close()
    } catch {
      setError('Export failed. Try a smaller photo.')
    }
  }
  function choose(engine) {
    vision.setEngine(engine)
    close()
    if (vision.photo.file) onFile(vision.photo.file, engine)
  }
  return (
    <dialog ref={dialog} aria-labelledby="modal-title" onCancel={close} {...props(s.dialog)}>
      <VStack gap={4}>
        <header {...props(s.split)}>
          <h2 id="modal-title" {...props(s.section)}>
            {titles[mode]}
          </h2>
          <Tool name="Close" icon={X} onClick={close} />
        </header>
        {mode === 'camera' && (
          <CameraInput
            onCapture={(file) => {
              close()
              onFile(file)
            }}
          />
        )}
        {mode === 'export' && (
          <>
            <p {...props(s.sub)}>
              Export {items.length} visible {items.length === 1 ? 'object' : 'objects'} at the current
              confidence cutoff.
            </p>
            <button {...props(s.action, s.cta)} onClick={() => save('png')}>
              <ImageDown size={18} />
              Annotated PNG
            </button>
            <button {...props(s.action)} onClick={() => save('json')}>
              <FileJson size={18} />
              Detection data · JSON
            </button>
            {error && <p role="alert">{error}</p>}
          </>
        )}
        {mode === 'engine' && (
          <>
            <p {...props(s.sub)}>
              On this device, your photos stay in your browser. The first scan downloads about 47 MB of
              model files.
            </p>
            <button {...props(s.action)} onClick={() => choose('device')}>
              <Monitor size={18} />
              On this device{vision.engine === 'device' && <Check size={16} />}
            </button>
            <p {...props(s.sub)}>
              Server mode sends {vision.photo.file ? 'this photo and subsequent photos' : 'new photos'}{' '}
              to SmartSight on Render for analysis. The first request may take a minute. This choice
              resets on reload.
            </p>
            <button {...props(s.action)} onClick={() => choose('server')}>
              <Cloud size={18} />
              {vision.photo.file ? 'Send to server' : 'Use server'}
              {vision.engine === 'server' && <Check size={16} />}
            </button>
          </>
        )}
        {mode === 'help' && (
          <>
            <p>
              Upload, drop or paste a JPEG, PNG or WebP photo up to 10 MB and 16 megapixels. Camera
              captures work too.
            </p>
            <p {...props(s.sub)}>
              Select a box or a result to see its position and size. Lower the confidence cutoff to
              include more guesses, or raise it to hide uncertain ones. Scores are estimates and labels
              can be wrong.
            </p>
            <p {...props(s.sub)}>
              The example uses saved YOLOX-S results from the included coastal scene. Your own scans run
              on this device unless you choose server mode.
            </p>
            <details>
              <summary {...props(s.link)}>Browse all 80 categories</summary>
              <p {...props(s.tiny)}>{model.classes.join(' · ')}</p>
            </details>
            <HStack gap={2}>
              <a
                {...props(s.link)}
                href="https://github.com/Megvii-BaseDetection/YOLOX"
                target="_blank"
                rel="noreferrer"
              >
                YOLOX-S ↗
              </a>
              <a {...props(s.link)} href="/YOLOX-LICENSE.txt" target="_blank" rel="noreferrer">
                Model license ↗
              </a>
            </HStack>
          </>
        )}
      </VStack>
    </dialog>
  )
}
