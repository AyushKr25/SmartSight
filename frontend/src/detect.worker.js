import { env, InferenceSession, Tensor } from 'onnxruntime-web/wasm'
import model from './model.json'

env.wasm.numThreads = 1
env.wasm.wasmPaths = new URL('/models/', self.location.origin).href
const size = model.input
let session

function iou(a, b) {
  const w = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]))
  const h = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]))
  const area = (box) => (box[2] - box[0]) * (box[3] - box[1])
  return (w * h) / (area(a) + area(b) - w * h)
}

function decode(data, width, height) {
  const candidates = []
  const clip = (v) => Math.max(0, Math.min(1, v))
  let i = 0
  for (const stride of [8, 16, 32]) {
    for (let y = 0; y < size / stride; y++) {
      for (let x = 0; x < size / stride; x++, i += 85) {
        if (data[i + 4] < 0.1) continue
        let id = 0
        for (let c = 1; c < 80; c++) {
          if (data[i + 5 + c] > data[i + 5 + id]) id = c
        }
        const confidence = data[i + 4] * data[i + 5 + id]
        if (confidence < 0.1) continue
        const cx = (data[i] + x) * stride,
          cy = (data[i + 1] + y) * stride
        const w = (Math.exp(data[i + 2]) * stride) / 2,
          h = (Math.exp(data[i + 3]) * stride) / 2
        const bbox = [
          clip((cy - h) / height),
          clip((cx - w) / width),
          clip((cy + h) / height),
          clip((cx + w) / width),
        ]
        if (bbox[2] <= bbox[0] || bbox[3] <= bbox[1]) continue
        candidates.push({ bbox, confidence, class_id: id, class_name: model.classes[id] })
      }
    }
  }
  const results = []
  for (const obj of candidates.sort((a, b) => b.confidence - a.confidence).slice(0, 1500)) {
    if (
      !results.some((prev) => iou(obj.bbox, prev.bbox) > (obj.class_id === prev.class_id ? 0.45 : 0.85))
    ) {
      results.push(obj)
    }
    if (results.length === 100) break
  }
  return results
}

self.onmessage = async ({ data: { id, pixels, width, height } }) => {
  try {
    if (!session) {
      self.postMessage({ id, status: 'Loading detector · 47 MB on first use' })
      const url = '/models/yolox-s-' + model.sha256.slice(0, 10) + '.onnx'
      session = await InferenceSession.create(new URL(url, self.location.origin).href, {
        executionProviders: ['wasm'],
      })
    }
    self.postMessage({ id, status: 'Finding objects on this device…' })
    const plane = size * size
    const input = new Float32Array(3 * plane)
    for (let i = 0; i < plane; i++) {
      input[i] = pixels[4 * i + 2]
      input[i + plane] = pixels[4 * i + 1]
      input[i + 2 * plane] = pixels[4 * i]
    }
    const { output } = await session.run({ images: new Tensor('float32', input, [1, 3, size, size]) })
    self.postMessage({ id, detections: decode(output.data, width, height) })
    output.dispose()
  } catch {
    self.postMessage({
      id,
      error: 'Couldn’t run the detector locally. Retry or choose server processing.',
    })
  }
}
