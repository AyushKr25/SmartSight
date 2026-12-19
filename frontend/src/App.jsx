import { useEffect, useRef, useState } from 'react'
import { props } from '@stylexjs/stylex'
import { HStack } from '@astryxdesign/core/Layout'
import {
  Camera,
  Upload,
  CircleHelp,
  ArrowUpRight,
  Monitor,
  Cloud,
  ChevronDown,
  X,
  Cpu,
} from 'lucide-react'
import { Dialog, Tool } from './Dialogs'
import { Inspector, Viewer } from './Workspace'
import { useVision, colors } from './vision'
import { s } from './styles'

export default function App() {
  const vision = useVision()
  const { photo, engine, status, error, setError, analyze } = vision
  const input = useRef()
  const [mode, open] = useState(null)
  const [cutoff, setCutoff] = useState(30)
  const [selection, select] = useState(null)
  const [hover, onHover] = useState(null)
  const [expanded, setExpanded] = useState(false)
  const [boxes, show] = useState(true)
  const [dragging, drag] = useState(false)
  const items = photo.detections
    .filter((d) => d.confidence >= cutoff / 100)
    .map((item, index) => ({ ...item, index, color: colors[index % colors.length] }))

  function clear() {
    select(null)
    onHover(null)
  }
  function onFile(file, target) {
    clear()
    setExpanded(false)
    show(true)
    analyze(file, target)
  }
  useEffect(() => {
    function keyboard(e) {
      if (e.key === 'Escape' && !mode) {
        if (expanded) setExpanded(false)
        else clear()
      }
    }
    function paste(e) {
      if (!mode && e.clipboardData.files.length) onFile(e.clipboardData.files[0])
    }
    window.addEventListener('keydown', keyboard)
    window.addEventListener('paste', paste)
    return () => {
      window.removeEventListener('keydown', keyboard)
      window.removeEventListener('paste', paste)
    }
  })
  const shared = {
    vision: {
      ...vision,
      reset: () => {
        clear()
        show(true)
        setCutoff(30)
        vision.reset()
      },
    },
    items,
    focus: hover ?? selection,
    onHover,
    onSelect: (index) => {
      select(index === selection ? null : index)
      onHover(null)
      show(true)
    },
  }
  const Device = engine === 'device' ? Monitor : Cloud
  return (
    <article
      {...props(s.page)}
      onDragOver={(e) => {
        e.preventDefault()
        if (!mode) drag(true)
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) drag(false)
      }}
      onDrop={(e) => {
        e.preventDefault()
        drag(false)
        if (!mode) onFile(e.dataTransfer.files[0])
      }}
    >
      <header {...props(s.header)} inert={expanded}>
        <nav {...props(s.wrap, s.nav)}>
          <h2 {...props(s.brand)}>
            <img alt="" src="/mark.svg" width="34" height="34" />
            SmartSight
          </h2>
          <HStack align="center" gap={2}>
            <button {...props(s.link)} onClick={() => open('help')} aria-label="Guide">
              <CircleHelp size={18} />
              <bdi {...props(s.hide)}>Guide</bdi>
            </button>
            <i {...props(s.line)} />
            <a
              {...props(s.link)}
              href="https://github.com/AyushKr25/SmartSight"
              target="_blank"
              rel="noreferrer"
            >
              GitHub
              <ArrowUpRight size={16} />
            </a>
          </HStack>
        </nav>
      </header>
      <main {...props(s.wrap)}>
        <section {...props(s.intro)} inert={expanded}>
          <hgroup>
            <h1 {...props(s.title)}>Object detection</h1>
            <p {...props(s.sub)}>Drop or paste a photo to find and label objects</p>
          </hgroup>
          <nav {...props(s.actions)} aria-label="Add a photo">
            <input
              hidden
              type="file"
              ref={input}
              accept="image/png,image/jpeg,image/webp"
              onChange={(e) => {
                onFile(e.target.files[0])
                e.target.value = ''
              }}
            />
            <button {...props(s.action)} onClick={() => open('camera')}>
              <Camera size={18} />
              Camera
            </button>
            <button {...props(s.action, s.cta)} onClick={() => input.current.click()}>
              <Upload size={18} />
              Upload image
            </button>
          </nav>
        </section>
        {error && (
          <section {...props(s.message)} role="alert">
            <p>{error}</p>
            {photo.file && (
              <button {...props(s.link)} onClick={() => onFile(photo.file)}>
                Retry
              </button>
            )}
            <Tool name="Dismiss" icon={X} onClick={() => setError('')} />
          </section>
        )}
        <section {...props(s.grid)}>
          <Viewer
            {...shared}
            {...{ expanded, boxes }}
            expand={() => setExpanded(!expanded)}
            toggle={() => {
              clear()
              show(!boxes)
            }}
          />
          {!expanded && (
            <Inspector
              {...shared}
              {...{ selection, cutoff, open }}
              setCutoff={(value) => {
                clear()
                setCutoff(value)
              }}
            />
          )}
        </section>
        <footer {...props(s.footer)} inert={expanded}>
          <button {...props(s.link)} disabled={!!status} onClick={() => open('engine')}>
            <Device size={18} />
            {engine === 'device' ? 'On this device' : 'Render server'}
            <ChevronDown size={16} />
          </button>
          <HStack align="center" gap={2}>
            <Cpu size={16} />
            YOLOX-S · 80 classes
          </HStack>
        </footer>
      </main>
      {mode && <Dialog {...{ mode, vision, items, onFile }} close={() => open(null)} />}
      {dragging && <section {...props(s.drop)}>Drop your photo to scan</section>}
    </article>
  )
}
