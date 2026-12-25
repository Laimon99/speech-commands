class SpeechCapture extends AudioWorkletProcessor {
  process(inputs) {
    const mono = inputs[0]?.[0];
    if (mono) this.port.postMessage(mono);
    return true;
  }
}
registerProcessor("speech-capture", SpeechCapture);
