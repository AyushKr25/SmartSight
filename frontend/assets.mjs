// Vercel may only check out frontend/. Verify the release in either build context.
import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdir, readFile, writeFile, copyFile } from 'node:fs/promises'

const info = JSON.parse(await readFile('./src/model.json'))
const model = '../backend/model/onnx/yolox_s.onnx'
const dir = 'public/models'
const target = dir + '/yolox-s-' + info.sha256.slice(0, 10) + '.onnx'
await mkdir(dir, { recursive: true })
async function download() {
  const res = await fetch(info.source, { signal: AbortSignal.timeout(90000) })
  if (!res.ok) throw Error('Model download failed: ' + res.status)
  return new Uint8Array(await res.arrayBuffer())
}
const bytes = existsSync(model)
  ? await readFile(model)
  : existsSync(target)
    ? await readFile(target)
    : await download()
if (createHash('sha256').update(bytes).digest('hex') !== info.sha256) {
  throw Error('YOLOX release checksum mismatch')
}
await writeFile(target, bytes)
for (const extension of ['wasm', 'mjs']) {
  const file = 'ort-wasm-simd-threaded.' + extension
  await copyFile('node_modules/onnxruntime-web/dist/' + file, dir + '/' + file)
}
