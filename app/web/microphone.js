export function bindRecorder(root, {
  apiPrefix = '/api', workletUrl = '/capture.js',
  onTranscript, onActive = () => {}, onStart = () => {}, readyMessage = 'Текст бэлэн.',
}) {
  const startButton = root.querySelector('#start')
  const stopButton = root.querySelector('#stop')
  const cancelButton = root.querySelector('#cancel')
  const status = root.querySelector('#status')
  const transcript = root.querySelector('#transcript')
  const language = root.querySelector('#language')
  const rate = 16000
  const block = 8192
  const limit = 30 * rate

  let active = null

  function show(state, message) {
    status.dataset.state = state
    status.textContent = message
    startButton.disabled = active !== null
    stopButton.disabled = active?.phase !== 'listening'
    cancelButton.disabled = active === null
    language.disabled = active !== null
    onActive(active !== null)
  }

  function stopMicrophone(run) {
    clearTimeout(run.captureTimer)
    clearTimeout(run.flushTimer)
    run.stream?.getTracks().forEach(track => track.stop())
    if (run.context && run.context.state !== 'closed') void run.context.close().catch(() => {})
  }

  function end(run, state, message) {
    if (active !== run) return
    active = null
    run.controller.abort()
    stopMicrophone(run)
    show(state, message)
  }

  function pcm(chunks, maxSamples = limit) {
    const length = Math.min(maxSamples, chunks.reduce((total, samples) => total + samples.length, 0))
    const bytes = new DataView(new ArrayBuffer(length * 2))
    let index = 0
    for (const samples of chunks) {
      for (const sample of samples) {
        if (index === length) return bytes.buffer
        const safe = Math.max(-1, Math.min(1, sample))
        bytes.setInt16(2 * index++, safe < 0 ? safe * 32768 : safe * 32767, true)
      }
    }
    return bytes.buffer
  }

  async function request(run, path, body) {
    const response = await fetch(apiPrefix + path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body,
      signal: run.controller.signal,
    })
    const result = await response.json()
    if (!response.ok) throw new Error(result.error ?? 'Үйлчилгээ ажиллахгүй байна.')
    return result
  }

  function fail(run, error) {
    if (active === run) end(run, 'error', error.message || 'Бичлэг боловсруулахад алдаа гарлаа.')
  }

  async function decode(run) {
    if (active !== run || run.phase !== 'finishing') return
    run.phase = 'transcribing'
    stopMicrophone(run)
    show('transcribing', 'Яриаг текст болгож байна…')
    try {
      if (run.samples === 0) {
        end(run, 'no-speech', 'Яриа илрээгүй.')
        return
      }
      const result = await request(run, '/transcribe/' + language.value, pcm(run.chunks))
      if (active !== run) return
      if (result.status === 'no_speech') {
        end(run, 'no-speech', 'Танигдах яриа олдсонгүй.')
        return
      }
      onTranscript(result.text)
      end(run, 'done', readyMessage)
    } catch (error) {
      fail(run, error)
    }
  }

  function finish(run) {
    if (active !== run || run.phase !== 'listening') return
    run.phase = 'finishing'
    show('finishing', 'Бичлэг дуусаж байна…')
    run.node.port.postMessage('flush')
    run.flushTimer = setTimeout(() => void decode(run), 600)
  }

  async function detect(run, audio, samplesSeen) {
    if (active !== run || run.phase !== 'listening') return
    const { speech } = await request(run, '/vad', audio)
    if (active !== run || run.phase !== 'listening') return
    if (speech) {
      run.speaking = true
      run.silence = 0
      show('speech', 'Яриа илэрлээ. Бичиж байна…')
    } else if (run.speaking) {
      run.silence += block / rate
      if (run.silence >= 1) finish(run)
    } else if (samplesSeen >= 8 * rate) {
      end(run, 'no-speech', 'Яриа илрээгүй. Бичих товчийг дарж дахин оролдоно уу.')
    }
  }

  function receive(run, { samples, last }) {
    if (active !== run || !['listening', 'finishing'].includes(run.phase)) return
    const previous = run.chunks.at(-1)
    const remaining = limit - run.samples
    if (remaining > 0 && samples.length) {
      const chunk = samples.subarray(0, remaining)
      run.chunks.push(chunk)
      run.samples += chunk.length
    }
    if (last) {
      void decode(run)
    } else if (run.samples >= limit) {
      finish(run)
    } else if (run.phase === 'listening') {
      const audio = pcm(previous ? [previous, samples] : [samples])
      const samplesSeen = run.samples
      run.queue = run.queue.then(() => detect(run, audio, samplesSeen)).catch(error => {
        if (run.phase === 'listening') fail(run, error)
      })
    }
  }

  async function start() {
    if (active) return
    onStart()
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
      show('unsupported', 'Микрофон ашиглах боломжгүй. Хуудсыг локал хаягаар дэмждэг браузерт нээнэ үү.')
      return
    }
    const run = {
      phase: 'permission', controller: new AbortController(), chunks: [], samples: 0,
      speaking: false, silence: 0, queue: Promise.resolve(),
    }
    active = run
    show('permission', 'Микрофоны зөвшөөрөл хүлээж байна…')
    try {
      run.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 }, video: false })
      if (active !== run) {
        stopMicrophone(run)
        return
      }
      const track = run.stream.getAudioTracks()[0]
      track.addEventListener('ended', () => {
        if (run.phase === 'listening' || run.phase === 'permission') {
          end(run, 'no-device', 'Микрофоны холболт тасарсан.')
        }
      })
      run.context = new AudioContext({ sampleRate: rate })
      if (run.context.sampleRate !== rate) throw new Error('Браузер 16 кГц бичлэг дэмжихгүй байна.')
      await run.context.audioWorklet.addModule(workletUrl)
      if (active !== run) return
      run.node = new AudioWorkletNode(run.context, 'jarvis-capture', {
        channelCount: 1, channelCountMode: 'explicit',
      })
      run.node.port.onmessage = event => receive(run, event.data)
      run.node.addEventListener('processorerror', () => end(run, 'error', 'Микрофоны аудио тасарлаа.'))
      run.context.createMediaStreamSource(run.stream).connect(run.node)
      // A connected destination keeps audio processing active. The worklet outputs silence.
      run.node.connect(run.context.destination)
      await run.context.resume()
      if (active !== run) return
      run.phase = 'listening'
      run.captureTimer = setTimeout(() => finish(run), 32000)
      show('listening', 'Сонсож байна. Ярьж эхэлнэ үү.')
    } catch (error) {
      if (error.name === 'NotFoundError' || error.name === 'NotReadableError') {
        end(run, 'no-device', 'Микрофон олдсонгүй эсвэл өөр апп ашиглаж байна.')
      } else if (error.name === 'NotAllowedError') {
        end(run, 'permission-denied', 'Микрофоны зөвшөөрөл өгөөгүй байна.')
      } else {
        fail(run, error)
      }
    }
  }

  const stop = () => active && finish(active)
  const cancel = () => active && end(active, 'cancelled', 'Бичлэгийг цуцаллаа.')
  startButton.addEventListener('click', start)
  stopButton.addEventListener('click', stop)
  cancelButton.addEventListener('click', cancel)
  window.addEventListener('pagehide', cancel)
  show('idle', 'Бичихэд бэлэн.')

  return () => {
    cancel()
    startButton.removeEventListener('click', start)
    stopButton.removeEventListener('click', stop)
    cancelButton.removeEventListener('click', cancel)
    window.removeEventListener('pagehide', cancel)
  }
}

const standalone = document.querySelector('[data-speech-standalone]')
if (standalone) {
  const transcript = standalone.querySelector('#transcript')
  bindRecorder(standalone, {
    onStart: () => { transcript.value = '' },
    onTranscript: text => { transcript.value = text },
  })
}
