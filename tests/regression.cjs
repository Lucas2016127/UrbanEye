// Run with node --test tests/regression.cjs. No network, camera or external packages.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const read = file => fs.readFileSync(path.join(root, file), 'utf8');
const manifest = JSON.parse(read('models/obstacle-yolo/model-manifest.json'));
const noop = () => {};

function element() {
  return {
    classList: { add: noop, toggle: noop, remove: noop }, value: '', children: [],
    disabled: false, readyState: 4, currentTime: 1, videoWidth: 640, videoHeight: 480,
    setAttribute: noop, removeAttribute: noop, addEventListener: noop, removeEventListener: noop,
    prepend: noop, replaceChildren: noop, load: noop, pause: noop, play: async () => {},
    getContext: () => ({
      drawImage: noop, fillRect: noop, clearRect: noop,
      getImageData: () => ({ data: new Uint8ClampedArray(16) })
    })
  };
}

function check(name, run, file = 'first_part.html') {
  test(file + ' / ' + name, async () => {
    const elements = new Map(), timers = new Map(), vibrations = [];
    let serial = 0;
    const clock = { now: 10000 };
    const context = {
      URL, Blob, assert, clock, vibrations, noop, timers,
      console: { ...console, warn: noop },
      location: new URL('http://localhost/first_part.html'),
      performance: { now: () => clock.now },
      document: {
        baseURI: 'http://localhost/first_part.html',
        getElementById(id) {
          if (!elements.has(id)) elements.set(id, element());
          return elements.get(id);
        },
        addEventListener: noop, createElement: element, querySelector: element
      },
      navigator: {
        vibrate: value => vibrations.push(value),
        mediaDevices: { getUserMedia: async () => ({
          active: true, getTracks: () => [], getVideoTracks: () => [{ readyState: 'live', enabled: true }]
        }) }
      },
      localStorage: { getItem: () => null, setItem: noop, removeItem: noop },
      setTimeout(fn, ms) { timers.set(++serial, { fn, ms }); return serial; },
      clearTimeout: id => timers.delete(id),
      clearInterval: noop, setInterval: noop, cancelAnimationFrame: noop, addEventListener: noop,
      fetch: async file => ({
        ok: true, json: async () => JSON.parse(read(file)),
        arrayBuffer: async () => Uint8Array.from(fs.readFileSync(path.join(root, file))).buffer
      }),
      async fire(ms) {
        for (let i = 0; i < 20; i++) await Promise.resolve();
        const match = [...timers].find(([, timer]) => timer.ms === ms);
        assert.ok(match, 'missing timer ' + ms);
        timers.delete(match[0]);
        match[1].fn();
        for (let i = 0; i < 20; i++) await Promise.resolve();
      }
    };
    context.window = context;
    const script = read(file).split('<script>')[1].split('</script>')[0];
    const init = `
      started = true;
      activeSession = 1;
      video.srcObject = await navigator.mediaDevices.getUserMedia();
      knownHeightInput.value = '1.7';
      knownDistanceInput.value = '2';
      if (typeof loadModelManifest === 'function') {
        await loadModelManifest();
        visionMode = 'webgpu';
      }
    `;
    await vm.runInNewContext(script + '\n(async () => {' + init + 'await (' + run + ')()})()', context, { filename: file });
  });
}

for (const file of ['first_part.html', '迭代/4.0.html']) {
  check('校準中止後可再次校準', async () => {
    detectionModel = { detect: async () => [] };
    const task = calibrateCamera();
    stopCamera();
    await task;
    loadDetectionModel = async () => ({ detect: async () => [] });
    loadDepthModel = noop;
    await startCamera();
    assert.equal(started, true);
    assert.equal(calibrateBtn.disabled, false);
    assert.equal(calibrationInProgress, false);
  }, file);

  check('只校準中央完整物件，輸入框不會即時改變估距', async () => {
    depthDisabled = true;
    const target = { class: 'hanging_branc', score: 0.86, bbox: [190, 140, 250, 200] };
    const clipped = { class: 'car', score: 0.97, bbox: [0, 370, 140, 110] };
    detectionModel = { detect: async () => [target, clipped] };
    knownHeightInput.value = '0.6';
    await calibrateCamera();
    assert.equal(activeCalibratedClass, target.class);
    knownHeightInput.value = '1.2';
    assert.ok(Math.abs(estimateDistanceInfo(target, 640, 480).distance - 2) < 0.001);
    assert.equal(selectCalibrationTarget([clipped], 640, 480), undefined);
  }, file);

  check('兩側障礙不建議轉向，緊急震動不被短震動覆蓋', async () => {
    depthDisabled = true;
    detectionModel = { detect: async () => [
      { class: 'hanging_branc', bbox: [20, 40, 90, 330], score: 0.97 },
      { class: 'hanging_branc', bbox: [510, 40, 90, 320], score: 0.95 }
    ] };
    await detectObstacle(1);
    assert.match(lastAlert.textContent, /左右兩側/);
    assert.doesNotMatch(lastAlert.textContent, /轉/);
    triggerDistancePulse(1);
    assert.equal(vibrations.length, 1);
    assert.deepEqual([...vibrations[0]], [120, 60, 120, 60, 180]);
  }, file);

  check('無畫面、凍結或相機停止時不能報安全', async () => {
    detectionModel = { detect: async () => [] };
    video.videoWidth = 0;
    await detectObstacle(1);
    assert.equal(riskValue.textContent, '等待畫面');
    video.videoWidth = 640;
    assert.ok(hasCurrentVideoFrame());
    clock.now += 1600;
    assert.equal(hasCurrentVideoFrame(), false);
    video.currentTime++;
    assert.ok(hasCurrentVideoFrame());
    video.srcObject = { active: false };
    await detectObstacle(1);
    assert.equal(experimentRecords.length, 0);
    assert.equal(detectValue.textContent, '無法判斷');
  }, file);
}

check('輕微傾斜或短暫大幅晃動不會播報，障礙警報繼續運作', async () => {
  const messages = [];
  speak = message => messages.push(message);
  function sample(beta, gamma) {
    clock.now += 100;
    updateDevicePitch({ beta, gamma });
  }
  for (let i = 0; i < 40; i++) sample(90, 45);
  for (let i = 0; i < 40; i++) sample(35, 0);
  resetPose();
  for (let i = 0; i < 19; i++) sample(90, 75);
  for (let i = 0; i < 30; i++) sample(90, 0);
  assert.equal(orientationWatchdogPaused, false);
  assert.equal(orientationInvalidSince, null);
  assert.equal(messages.length, 0);
  let stops = 0;
  speakEmergencyStop = () => stops++;
  handleAlert({ threatLevel: 'emergency', direction: 'center', areaExpansionRate: 1 }, null, '');
  assert.equal(stops, 1);
});

check('持續大幅傾斜才播報，界線附近不重複，回正後可再次提醒', async () => {
  const messages = [];
  speak = message => messages.push(message);
  for (const [beta, gamma] of [[90, 60], [90, -70], [25, 0], [155, 0]]) {
    resetPose();
    const before = messages.length;
    for (let i = 0; i < 20; i++) {
      updateDevicePitch({ beta, gamma });
      clock.now += 100;
    }
    assert.equal(messages.length, before);
    updateDevicePitch({ beta, gamma });
    assert.equal(orientationWatchdogPaused, true);
    assert.equal(messages.length, before + 1);
    assert.match(messages.at(-1), /鏡頭歪咗/);
    for (let i = 0; i < 40; i++) {
      clock.now += 100;
      devicePitchDeg = 0;
      deviceRollDeg = i % 2 ? 58 : 62;
      rollAvailable = true;
      recordPitchAngleSample(true);
    }
    assert.equal(messages.length, before + 1);
    assert.equal(orientationWatchdogPaused, true);
    deviceRollDeg = 50;
    recordPitchAngleSample(true);
    assert.equal(orientationWatchdogPaused, false);
    assert.equal(orientationWatchdogResumeAlertPending, true);
  }
});

check('直立時重力讀數排除 gamma 誤報，真正側倒仍會提示', async () => {
  let prompts = 0;
  speak = () => prompts++;
  for (const sideways of [false, true]) {
    resetPose();
    for (let i = 0; i < 35; i++) {
      clock.now += 100;
      updateDevicePitch({ beta: 90, gamma: 75 });
      updateDeviceMotion({
        timeStamp: clock.now,
        accelerationIncludingGravity: sideways
          ? { x: 9.5, y: 2.5, z: 0 } : { x: 0, y: 9.8, z: 0 }
      });
    }
    assert.equal(orientationWatchdogPaused, sideways);
    assert.equal(prompts, sideways ? 1 : 0);
  }
});

check('定時器不能偽造姿態樣本，過期後等候新數據', async () => {
  updateDevicePitch({ beta: 90, gamma: 0 });
  for (let i = 0; i < 5; i++) { clock.now += 100; recordPitchAngleSample(); }
  assert.equal(pitchAngleSamples.length, 1);
  assert.equal(estimateGroundDistanceUncertainty(3).accepted, false);
  for (let i = 0; i < 3; i++) { clock.now += 100; updateDevicePitch({ beta: 90, gamma: 0 }); }
  assert.equal(estimateGroundDistanceUncertainty(3).accepted, true);
  clock.now += 5000;
  assert.equal(captureFrame().pose.orientationAvailable, false);
  assert.equal(pitchAngleSamples.length, 0);
  assert.equal(estimateGroundDistanceUncertainty(3).accepted, false);
});

check('頭部警報與 CSV 同步，優先於低風險，讓位予急停，兩次未發現後解除', async () => {
  depthAvailable = true;
  selectedModelMode = 'coco';
  let predictions = [];
  detectionModel = { detect: async () => predictions };
  let region = { bbox: [220, 50, 80, 80], mode: 'relative', areaRatio: 0.21 };
  runDepthInference = async frame => {
    latestDepthFrameId = frame.frameId;
    latestDepthTime = frame.capturedAt;
    return { headHazardRegion: region };
  };
  async function next(ms) {
    clock.now += ms;
    video.currentTime += ms / 1000;
    await detectObstacle(1);
  }
  for (let i = 0; i < 3; i++) await next(100);
  assert.equal(experimentRecords.at(-1).object, '頭部未知障礙');
  predictions = [{ class: 'person', score: 0.95, bbox: [20, 30, 60, 120] }];
  await next(100);
  assert.match(lastAlert.textContent, /中風險.*未知障礙/);
  assert.equal(experimentRecords.at(-1).headHazard, true);
  assert.equal(experimentRecords.at(-1).object, 'person');
  predictions = [{ class: 'hanging_branc', score: 0.95, bbox: [200, 40, 90, 330] }];
  await next(100);
  assert.match(lastAlert.textContent, /高風險/);
  predictions = [];
  region = null;
  await next(700);
  assert.match(lastAlert.textContent, /中風險/);
  await next(700);
  assert.equal(headHazardAlertLatched, false);
  assert.equal(experimentRecords.at(-1).object, '無');
});

check('WASM 逾時會終止 Worker 並限制重試次數', async () => {
  let terminated = 0;
  createVisionWorker = async mode => {
    visionMode = mode;
    visionWorker = { postMessage: noop, terminate: () => terminated++ };
    return mode;
  };
  await createVisionWorker('wasm');
  detectionModel = createOnnxModelAdapter('wasm');
  riskValue.textContent = '安全';
  for (let i = 0; i < 3; i++) {
    const task = detectObstacle(activeSession);
    await fire(1250);
    await task;
    assert.notEqual(riskValue.textContent, '安全');
    assert.equal(activeInferenceWork, null);
    assert.equal(pendingVisionRequests.size, 0);
    assert.equal(terminated, i + 1);
  }
  assert.equal(modelRecoveryDisabled, true);
  assert.equal(backendSwitchBtn.disabled, false);
  assert.equal(backendSwitchBtn.hidden, false);
});

check('補掃逾時會解除阻塞，恢復主偵測', async () => {
  depthDisabled = true;
  let terminated = false;
  visionWorker = { postMessage: noop, terminate: () => { terminated = true; } };
  const adapter = createOnnxModelAdapter('webgpu');
  detectionModel = { provider: 'webgpu', detect: async frame => frame.region ? adapter.detect(frame) : [] };
  createVisionWorker = async mode => { visionMode = mode; return mode; };
  const task = detectObstacle(activeSession);
  await fire(900);
  await task;
  assert.ok(terminated);
  assert.equal(activeInferenceWork, null);
  assert.equal(pendingVisionRequests.size, 0);
  assert.equal(detectionModel.provider, 'wasm');
  detectionModel.detect = async () => [];
  await detectObstacle(activeSession);
  assert.equal(experimentRecords.length, 2);
});

check('COCO 逾時不會誤切換 ONNX 引擎', async () => {
  selectedModelMode = 'coco';
  detectionModel = { detect: async () => new Promise(noop) };
  const task = detectObstacle(1);
  await fire(1250);
  await task;
  assert.equal(riskValue.textContent, '辨識失效');
  assert.equal(activeInferenceWork, null);
  assert.equal(activeSession, 1);
  assert.match(warningText.textContent, /COCO/);
});

check('全段廣東話距離合成有效，0.1 到 60 米沒有缺音', async () => {
  await preloadDistanceAudio();
  assert.ok(distanceAudio);
  for (const name of ['obstacleAhead', 'headHeightObstacle']) {
    for (let i = 1; i <= 600; i++) {
      const clip = buildDistancePrompt(name, i / 10);
      assert.equal(clip.type, 'audio/wav');
      const header = new DataView(await clip.slice(0, 44).arrayBuffer());
      assert.equal(header.getUint32(40, true), clip.size - 44);
      assert.equal(header.getUint32(4, true), clip.size - 8);
      assert.equal(header.getUint32(24, true), 22050);
    }
  }
  const sample = buildDistancePrompt('obstacleAhead', 1.5);
  assert.ok((sample.size - 44) / 44100 < 1.8);
  assert.equal(buildDistancePrompt('distanceUncertain', 2), null);
  assert.equal(buildDistancePrompt('obstacleAhead', null), null);
  assert.equal(buildDistancePrompt('obstacleAhead', 60.1), null);
});

check('本機提示不重複朗讀，急停會打斷米數，後備語音只調低距離音量', async () => {
  const spoken = [];
  window.SpeechSynthesisUtterance = class {
    constructor(text) { this.text = text; this.volume = 1; }
  };
  window.speechSynthesis = { cancel: noop, speak: speech => spoken.push(speech) };
  await preloadDistanceAudio();
  announcePrompt('obstacleAhead', '前方有障礙', true, 1.5);
  assert.match(localPromptAudio.src, /^blob:/);
  activeLocalPromptFinish(true);
  await Promise.resolve();
  assert.equal(spoken.length, 0);
  const bank = distanceAudio;
  distanceAudio = null;
  announcePrompt('obstacleAhead', '前方有障礙', true, 1.5);
  activeLocalPromptFinish(true);
  await Promise.resolve();
  assert.match(spoken[0].text, /1\.5/);
  assert.equal(spoken[0].rate, 1.25);
  assert.equal(spoken[0].volume, 0.55);
  distanceAudio = bank;
  announcePrompt('headHeightObstacle', '前方有頭部高度障礙物', true, 2);
  speakEmergencyStop(clock.now);
  await Promise.resolve();
  assert.equal(activeLocalPromptName, null);
  assert.equal(spoken.length, 2);
  assert.equal(spoken[1].text, '停！');
  assert.equal(spoken[1].volume, 1);
});

check('廣東話急停語音中斷時改用本地檔案，停止後不會重播', async () => {
  let current;
  window.SpeechSynthesisUtterance = class {};
  window.speechSynthesis = { cancel: noop, speak: speech => { current = speech; } };
  speakEmergencyStop(clock.now);
  current.onerror({ error: 'interrupted' });
  assert.equal(activeLocalPromptName, 'emergencyStop');
  assert.equal(localPromptAudio.src, './assets/audio/emergency-stop.wav');
  assert.equal(emergencySpeechActive, true);
  activeLocalPromptFinish(true);
  await Promise.resolve();
  assert.equal(emergencySpeechActive, false);
  speakEmergencyStop(clock.now);
  stopCamera();
  current.onerror({ error: 'interrupted' });
  assert.equal(activeLocalPromptName, null);
  assert.equal(emergencySpeechActive, false);
});

test('離線清單、資源與版本一致', () => {
  const cache = { self: { addEventListener: noop } };
  vm.runInNewContext(read('sw.js') + '\nthis.files = APP_SHELL; this.version = CACHE_VERSION;', cache);
  for (const file of cache.files) assert.ok(fs.existsSync(path.join(root, file)), file);
  assert.equal(JSON.parse(read('manifest.json')).version, cache.version);
  assert.equal(manifest.releaseVersion, cache.version);
  assert.ok(read('first_part.html').includes("APP_RELEASE_VERSION = '" + cache.version + "'"));
  new vm.Script(read('vision-worker.js'));
});

test('4.28 快照與主程式一致，子目錄可以解析模型路徑', () => {
  const snapshot = read('迭代/4.28.html').replaceAll('\r\n', '\n');
  const main = read('first_part.html').replaceAll('\r\n', '\n');
  assert.ok(snapshot.replace(/  <base href="\.\.\/" \/>\n/, '') === main);
  for (const file of ['迭代/4.0.html', '迭代/4.26.html', '迭代/4.27.html', '迭代/4.28.html']) {
    const html = read(file);
    assert.ok(html.includes('<base href="../" />'));
    for (const [, source] of html.matchAll(/<script src="([^"]+)"/g)) {
      assert.ok(fs.existsSync(path.resolve(root, source)), source);
    }
  }
});
