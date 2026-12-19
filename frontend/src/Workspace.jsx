import { useEffect, useRef } from 'react'
import { props } from '@stylexjs/stylex'
import { HStack, VStack } from '@astryxdesign/core/Layout'
import { Slider } from '@astryxdesign/core/Slider'
import {
  Maximize,
  Minimize,
  Eye,
  EyeOff,
  Image as Picture,
  RotateCcw,
  Download,
  Scan,
  MousePointer2,
} from 'lucide-react'
import { s } from './styles'
import { Tool } from './Dialogs'
import { percent, rect, title } from './vision'

function Box({ item, focus, onSelect, onHover, compact }) {
  const [y, x, b, r] = item.bbox
  const selected = focus === item.index
  const name = title(item.class_name)
  const label = name + ' ' + percent(item.confidence)
  const unit = (n) => n * 100 + '%'
  return (
    <button
      aria-label={'Inspect ' + label}
      aria-pressed={selected}
      {...props(
        s.box(
          unit(y),
          unit(x),
          unit(r - x),
          unit(b - y),
          item.color,
          focus == null || selected ? 1 : 0.24,
        ),
      )}
      onClick={() => onSelect(item.index)}
      onPointerEnter={(e) => {
        if (e.pointerType === 'mouse') onHover(item.index)
      }}
      onPointerLeave={() => onHover(null)}
    >
      {(!compact || selected) && (
        <strong {...props(s.label(item.color, y > 0.1, x > 0.68))}>
          {name} <bdi {...props(s.hide)}>{percent(item.confidence)}</bdi>
        </strong>
      )}
    </button>
  )
}

export function Viewer({ vision, items, focus, onSelect, onHover, expanded, expand, boxes, toggle }) {
  const { photo, status } = vision
  const ratio = photo.image_width / photo.image_height
  return (
    <section aria-label="Photo viewer" {...props(s.shell, expanded && s.fullscreen)}>
      <header {...props(s.toolbar)}>
        <HStack gap={2} align="center">
          <Picture size={18} strokeWidth={1.6} />
          <h2 {...props(s.filename)} title={photo.name}>
            {photo.name}
          </h2>
          {!photo.file && <small {...props(s.sample)}>Sample</small>}
        </HStack>
        <nav {...props(s.tools)} aria-label="Photo tools">
          {photo.file && <Tool name="Return to sample" icon={RotateCcw} onClick={vision.reset} />}
          <Tool
            name={boxes ? 'Hide boxes' : 'Show boxes'}
            icon={boxes ? Eye : EyeOff}
            onClick={toggle}
          />
          <i {...props(s.line)} />
          <Tool
            name={expanded ? 'Exit full screen' : 'Full screen'}
            icon={expanded ? Minimize : Maximize}
            onClick={expand}
          />
        </nav>
      </header>
      <section {...props(s.stage)}>
        <figure {...props(s.frame(String(ratio), expanded))}>
          <img
            {...props(s.image)}
            alt={photo.file ? 'Photo for detection' : 'A dog, ball, backpack and bicycle by the ocean'}
            src={photo.url}
            draggable="false"
          />
          {boxes &&
            items
              .slice()
              .sort((a, b) => area(b) - area(a))
              .map((item) => (
                <Box
                  key={item.index}
                  {...{ item, focus, onSelect, onHover }}
                  compact={items.length > 12}
                />
              ))}
        </figure>
        {status && (
          <section {...props(s.veil)} role="status">
            <Scan size={28} />
            {status}
            <button
              {...props(s.action)}
              onClick={() => {
                vision.stop()
                vision.setError('Analysis canceled.')
              }}
            >
              Cancel
            </button>
          </section>
        )}
      </section>
      <footer {...props(s.metrics)}>
        <HStack align="center" gap={2}>
          <Scan size={16} />
          {photo.image_width} × {photo.image_height}
        </HStack>
        <HStack align="center" gap={2}>
          <MousePointer2 size={16} />
          {boxes ? 'Select a box' : 'Boxes hidden'}
        </HStack>
      </footer>
    </section>
  )
}

function area({ bbox: [y, x, b, r] }) {
  return (b - y) * (r - x)
}

function Result({ photo, item, selected, highlighted, onSelect, onHover }) {
  const [x, y, w, h] = rect(item, photo)
  const name = title(item.class_name)
  return (
    <li>
      <button
        {...props(s.row, highlighted && s.selected)}
        aria-expanded={selected}
        onClick={() => onSelect(item.index)}
        onPointerEnter={(e) => {
          if (e.pointerType === 'mouse') onHover(item.index)
        }}
        onPointerLeave={() => onHover(null)}
      >
        <svg
          {...props(s.crop)}
          viewBox={[x, y, Math.max(1, w), Math.max(1, h)].join(' ')}
          preserveAspectRatio="xMidYMid slice"
          aria-hidden="true"
        >
          <image href={photo.url} width={photo.image_width} height={photo.image_height} />
        </svg>
        <VStack gap={2}>
          <strong {...props(s.item)}>
            <i {...props(s.dot(item.color))} />
            {name}
          </strong>
          <i {...props(s.bar)}>
            <i {...props(s.fill(item.color, percent(item.confidence)))} />
          </i>
        </VStack>
        <bdi {...props(s.fact)}>{(item.confidence * 100).toFixed(1)}%</bdi>
      </button>
      {selected && (
        <p {...props(s.detail)}>
          X {x} · Y {y} · {w} × {h} px · Class {item.class_id}
        </p>
      )}
    </li>
  )
}

export function Inspector({
  vision,
  items,
  focus,
  onHover,
  onSelect,
  selection,
  cutoff,
  setCutoff,
  open,
}) {
  const { photo, status } = vision
  const list = useRef()
  const classes = new Set(items.map((d) => d.class_id))
  useEffect(() => {
    if (selection == null) return
    const row = list.current?.children[selection]
    if (row) list.current.scrollTop = row.offsetTop - list.current.firstElementChild.offsetTop
  }, [selection])
  return (
    <aside {...props(s.shell, s.inspector)} aria-label="Detection inspector">
      <header {...props(s.split)}>
        <HStack gap={2} align="center">
          <h2 {...props(s.section)}>Detections</h2>
          <output {...props(s.count)}>{items.length}</output>
        </HStack>
        <small {...props(s.tiny)}>
          {classes.size} {classes.size === 1 ? 'class' : 'classes'}
        </small>
      </header>
      <VStack gap={2}>
        <section {...props(s.split)}>
          <p {...props(s.tiny)}>Minimum confidence</p>
          <output {...props(s.fact, s.accent)}>{cutoff}%</output>
        </section>
        <Slider
          label="Minimum confidence"
          isLabelHidden
          min={10}
          max={100}
          step={1}
          valueDisplay="none"
          value={cutoff}
          onChange={setCutoff}
        />
      </VStack>
      <section {...props(s.divider)}>
        <header {...props(s.split, s.tiny)}>
          <p>Object</p>
          <p>Confidence</p>
        </header>
        <ul {...props(s.list)} ref={list}>
          {items.map((item) => (
            <Result
              key={item.index}
              {...{ item, photo, onSelect, onHover }}
              highlighted={item.index === focus}
              selected={item.index === selection}
            />
          ))}
        </ul>
        {!items.length && (
          <p {...props(s.empty)} aria-live="polite">
            {status
              ? 'Scanning photo…'
              : vision.error
                ? 'Scan unavailable. Retry or select a new photo.'
                : photo.detections.length
                  ? 'No objects at this cutoff. Lower the minimum confidence to see more.'
                  : 'No objects found. Try a closer, brighter photo.'}
          </p>
        )}
      </section>
      <footer {...props(s.bottom)}>
        <button {...props(s.action, s.export)} disabled={!!status} onClick={() => open('export')}>
          <Download size={18} />
          Export results
        </button>
      </footer>
    </aside>
  )
}
