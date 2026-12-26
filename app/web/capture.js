class Capture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.buffer = new Float32Array(8192)
    this.offset = 0
    this.recording = true
    this.port.onmessage = () => {
      if (!this.recording) return
      this.recording = false
      this.send(true)
    }
  }

  send(last) {
    const samples = this.buffer.slice(0, this.offset)
    this.port.postMessage({ samples, last }, [samples.buffer])
    this.offset = 0
  }

  process(inputs) {
    if (!this.recording) return false
    const channel = inputs[0]?.[0]
    if (!channel) return true
    for (const sample of channel) {
      this.buffer[this.offset++] = sample
      if (this.offset === this.buffer.length) this.send(false)
    }
    return true
  }
}

registerProcessor('jarvis-capture', Capture)
