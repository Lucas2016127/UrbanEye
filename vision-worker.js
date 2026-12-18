let ortRuntime = null;
let runtimeMode = null;
let runtimeSessionId = 0;
let yoloSession = null;
let depthSession = null;
let gpuDevice = null;
let yoloInputData = null;
let depthInputData = null;
let depthInputSize = 0;
let yoloModelInputSize = 0;
let yoloClassNames = [];
let yoloPreprocess = null;
let airborneDepthClasses = new Set();
let yoloInferenceBusy = false;
const DEPTH_MEAN = [0.485, 0.456, 0.406];
const DEPTH_STD = [0.229, 0.224, 0.225];
const HEAD_HAZARD_MIN_BRIGHTNESS = 22;
const HEAD_HAZARD_RELATIVE_DEPTH_RATIO = 1.3;
const HEAD_HAZARD_MIN_AREA_RATIO = 0.015;
const HEAD_HAZARD_SAMPLE_STEP = 2;

self.onmessage = event => {
  void handleMessage(event.data);
};

async function handleMessage(message) {
  if (message.type === 'init') runtimeSessionId = message.sessionId;
  if (message.sessionId !== runtimeSessionId) return;
  const requestSessionId = message.sessionId;

  try {
    let response;
    if (message.type === 'init') {
      response = await initializeRuntime(message);
    } else if (message.type === 'detect') {
      response = await detect(message);
    } else if (message.type === 'init-depth') {
      response = await initializeDepthModel();
    } else if (message.type === 'depth') {
      response = await runDepthInference(message);
    } else {
      throw new Error(`Unknown Worker request: ${message.type}`);
    }
    if (requestSessionId !== runtimeSessionId) return;
    const { transfer, ...result } = response;
    self.postMessage(
      { type: 'response', requestId: message.requestId, sessionId: requestSessionId, ...result },
      transfer || []
    );
  } catch (error) {
    if (requestSessionId !== runtimeSessionId) return;
    const fatal = message.type === 'detect' && runtimeMode === 'webgpu';
    self.postMessage({
      type: 'response',
      requestId: message.requestId,
      sessionId: requestSessionId,
      error: error?.message || String(error),
      fatal
    });
  }
}

async function initializeRuntime({
  mode,
  loadYolo,
  sessionId,
  modelUrl,
  inputSize,
  classNames,
  preprocess,
  thinDepthClasses
}) {
  if (!['webgpu', 'wasm'].includes(mode)) throw new Error(`Unsupported execution mode: ${mode}`);
  if (loadYolo && (!Array.isArray(thinDepthClasses)
    || thinDepthClasses.some(name => typeof name !== 'string'))) {
    throw new Error('YOLO thin-depth class configuration is invalid');
  }
  if (loadYolo && (!Number.isInteger(inputSize) || inputSize <= 0
    || !Array.isArray(classNames) || !classNames.length || !modelUrl
    || !preprocess || !Number.isFinite(preprocess.scale)
    || !Array.isArray(preprocess.mean) || !Array.isArray(preprocess.std)
    || preprocess.mean.length !== 3 || preprocess.std.length !== 3
    || !preprocess.mean.every(Number.isFinite)
    || !preprocess.std.every(value => Number.isFinite(value) && value !== 0)
    || !['RGB', 'BGR'].includes(preprocess.colorOrder)
    || !Number.isFinite(preprocess.confidenceThreshold)
    || !Number.isFinite(preprocess.nmsIouThreshold))) {
    throw new Error('YOLO model manifest configuration is invalid');
  }
  runtimeMode = mode;
  yoloModelInputSize = inputSize;
  yoloClassNames = classNames || [];
  yoloPreprocess = preprocess || null;
  airborneDepthClasses = new Set(thinDepthClasses || []);

  const runtimeDirectory = new URL(
    mode === 'webgpu' ? './vendor/onnxruntime/webgpu/' : './vendor/onnxruntime/',
    self.location.href
  );
  const script = mode === 'webgpu' ? 'ort.webgpu.min.js' : 'ort.wasm.min.js';
  importScripts(new URL(script, runtimeDirectory).href);
  ortRuntime = self.ort;
  ortRuntime.env.wasm.wasmPaths = runtimeDirectory.href;
  ortRuntime.env.wasm.numThreads = 1;

  if (mode === 'webgpu') {
    if (!self.navigator.gpu) throw new Error('Worker 沒有 WebGPU API');
    const adapter = await self.navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('Worker 無法取得 WebGPU adapter');
    gpuDevice = await adapter.requestDevice();
    ortRuntime.env.webgpu.device = gpuDevice;
    const deviceSessionId = sessionId;
    void gpuDevice.lost.then(info => {
      if (deviceSessionId !== runtimeSessionId) return;
      self.postMessage({
        type: 'fatal',
        sessionId: deviceSessionId,
        error: `WebGPU device lost: ${info.message || info.reason || 'unknown reason'}`
      });
    });
  }

  if (loadYolo) {
    yoloSession = await ortRuntime.InferenceSession.create(
      new URL(modelUrl, self.location.href).href,
      { executionProviders: [mode] }
    );
  }
  return { provider: mode };
}

async function detect(message) {
  if (yoloInferenceBusy) throw new Error('YOLO inference is already running');
  yoloInferenceBusy = true;
  try {
    return await runYoloInference(message);
  } finally {
    yoloInferenceBusy = false;
  }
}

async function runYoloInference({ pixels, width, height, frameWidth, frameHeight, frameId, capturedAt, pose, region }) {
  if (!yoloSession) throw new Error('YOLO model is not initialized');
  if (width !== yoloModelInputSize || height !== yoloModelInputSize) {
    throw new Error(`YOLO input dimensions must be ${yoloModelInputSize}x${yoloModelInputSize}`);
  }
  const inputLength = 3 * width * height;
  if (!yoloInputData || yoloInputData.length !== inputLength) {
    yoloInputData = new Float32Array(inputLength);
  }
  const inputData = yoloInputData;
  const rgba = new Uint8Array(pixels);
  const planeSize = width * height;
  const { colorOrder, scale, mean, std } = yoloPreprocess;
  const channelMap = colorOrder === 'BGR' ? [2, 1, 0] : [0, 1, 2];
  for (let pixel = 0; pixel < planeSize; pixel++) {
    for (let channel = 0; channel < 3; channel++) {
      inputData[channel * planeSize + pixel] = (
        rgba[pixel * 4 + channelMap[channel]] * scale - mean[channel]
      ) / std[channel];
    }
  }

  const inputName = yoloSession.inputNames[0];
  const outputName = yoloSession.outputNames[0];
  const input = new ortRuntime.Tensor('float32', inputData, [1, 3, height, width]);
  const output = (await yoloSession.run({ [inputName]: input }))[outputName];
  const [, channels, count] = output.dims;
  const predictions = [];

  for (let index = 0; index < count; index++) {
    const centerX = output.data[index];
    const centerY = output.data[count + index];
    const boxWidth = output.data[2 * count + index];
    const boxHeight = output.data[3 * count + index];
    let score = 0;
    let classIndex = -1;
    for (let channel = 4; channel < channels; channel++) {
      const classScore = output.data[channel * count + index];
      if (classScore > score) {
        score = classScore;
        classIndex = channel - 4;
      }
    }
    if (score < 0.01 || classIndex < 0) continue;
    const left = Math.max(0, (centerX - boxWidth / 2) * frameWidth / width);
    const top = Math.max(0, (centerY - boxHeight / 2) * frameHeight / height);
    const right = Math.min(frameWidth, (centerX + boxWidth / 2) * frameWidth / width);
    const bottom = Math.min(frameHeight, (centerY + boxHeight / 2) * frameHeight / height);
    const className = yoloClassNames[classIndex];
    if (className && right > left && bottom > top) {
      predictions.push({ class: className, score, bbox: [left, top, right - left, bottom - top] });
    }
  }
  return {
    predictions: classWiseNms(
      predictions.filter(item => item.score >= (yoloPreprocess.confidenceThreshold || 0.35)),
      yoloPreprocess.nmsIouThreshold || 0.45
    ),
    frameId,
    capturedAt,
    width: frameWidth,
    height: frameHeight,
    pose,
    region: region || null
  };
}

async function initializeDepthModel() {
  if (depthSession) return { loaded: true };
  depthSession = await ortRuntime.InferenceSession.create(
    new URL('./vendor/depth-anything/model_quantized.onnx', self.location.href).href,
    { executionProviders: [runtimeMode] }
  );
  return { loaded: true };
}

async function runDepthInference({
  pixels,
  width,
  height,
  frameWidth,
  frameHeight,
  frameId,
  capturedAt,
  pose,
  depthScaleFactor,
  boxes,
  groundBoundaryY,
  focalLengthX,
  focalLengthY,
  headHazardRoi,
  headHazardScaleFactor,
  headHazardDistanceMeters
}) {
  if (!depthSession) throw new Error('Depth model is not initialized');
  const rgba = new Uint8Array(pixels);
  const planeSize = width * height;
  const inputLength = 3 * planeSize;
  if (!depthInputData || depthInputSize !== inputLength) {
    depthInputData = new Float32Array(inputLength);
    depthInputSize = inputLength;
  }
  const inputData = depthInputData;
  let brightnessSum = 0;
  for (let pixel = 0; pixel < planeSize; pixel++) {
    const red = rgba[pixel * 4];
    const green = rgba[pixel * 4 + 1];
    const blue = rgba[pixel * 4 + 2];
    brightnessSum += (red + green + blue) / 3;
    inputData[pixel] = (red / 255 - DEPTH_MEAN[0]) / DEPTH_STD[0];
    inputData[planeSize + pixel] = (green / 255 - DEPTH_MEAN[1]) / DEPTH_STD[1];
    inputData[2 * planeSize + pixel] = (blue / 255 - DEPTH_MEAN[2]) / DEPTH_STD[2];
  }

  const input = new ortRuntime.Tensor('float32', inputData, [1, 3, height, width]);
  const output = await depthSession.run({ pixel_values: input });
  const depth = output.predicted_depth.data;
  const boxEntries = boxes.map(entry => Array.isArray(entry)
    ? { bbox: entry, className: '' }
    : { bbox: entry.bbox, className: entry.className || '' });
  const samples = boxEntries.map(({ bbox: [x, y, boxWidth, boxHeight], className }, index) => {
    const sx = (x * width) / frameWidth;
    const sy = (y * height) / frameHeight;
    const sw = (boxWidth * width) / frameWidth;
    const sh = (boxHeight * height) / frameHeight;
    const cellValues = [];
    for (const yRatio of [0.2, 0.5, 0.8]) {
      for (const xRatio of [0.2, 0.5, 0.8]) {
        const centerX = Math.max(0, Math.min(width - 1, Math.floor(sx + sw * xRatio)));
        const centerY = Math.max(0, Math.min(height - 1, Math.floor(sy + sh * yRatio)));
        const radiusX = Math.max(1, Math.floor(sw * 0.06));
        const radiusY = Math.max(1, Math.floor(sh * 0.06));
        const values = [];
        for (let row = Math.max(0, centerY - radiusY); row <= Math.min(height - 1, centerY + radiusY); row++) {
          for (let col = Math.max(0, centerX - radiusX); col <= Math.min(width - 1, centerX + radiusX); col++) {
            const value = depth[row * width + col];
            if (Number.isFinite(value) && value > 0) values.push(value);
          }
        }
        if (values.length) cellValues.push(median(values));
      }
    }
    const disparity = cellValues.length ? median(cellValues) : null;
    const spread = cellValues.length
      ? median(cellValues.map(value => Math.abs(value - disparity))) / Math.max(disparity, 1e-6)
      : 1;
    const lowerQuartile = percentile(cellValues, 0.25);
    const upperQuartile = percentile(cellValues, 0.75);
    const foregroundSpread = Number.isFinite(lowerQuartile) && Number.isFinite(upperQuartile)
      ? (upperQuartile - lowerQuartile) / Math.max(Math.abs(upperQuartile), 1e-6)
      : 1;
    const slenderObject = airborneDepthClasses.has(className);
    const backgroundDominated = slenderObject && cellValues.length >= 4
      && upperQuartile > lowerQuartile * 1.4
      && cellValues.filter(value => value >= lowerQuartile + (upperQuartile - lowerQuartile) * 0.7).length <= 4;
    const foregroundPenalty = slenderObject
      ? Math.max(0.12, 1 - foregroundSpread / 0.6)
      : 1;
    const confidence = (cellValues.length / 9)
      * Math.max(0, 1 - spread / 0.35)
      * foregroundPenalty;
    const distance = Number.isFinite(depthScaleFactor) && depthScaleFactor > 0
      && Number.isFinite(disparity)
      ? depthScaleFactor / disparity
      : null;
    return {
      index,
      disparity,
      distance: Number.isFinite(distance) ? distance : null,
      confidence,
      spread,
      foregroundSpread,
      backgroundDominated,
      validSamples: cellValues.length
    };
  });
  const groundPlane = Number.isFinite(focalLengthX) && focalLengthX > 0
    && Number.isFinite(focalLengthY) && focalLengthY > 0
    ? fitGroundPlane({
        depth, width, height, frameWidth, frameHeight, frameId,
        boxes, groundBoundaryY, pose, focalLengthX, focalLengthY
      })
    : null;
  const brightness = brightnessSum / planeSize;
  const headHazardRegion = headHazardRoi && brightness >= HEAD_HAZARD_MIN_BRIGHTNESS
    ? findHeadHazardRegion({
        depth,
        width,
        height,
        frameWidth,
        frameHeight,
        roi: headHazardRoi,
        boxes: boxEntries,
        scaleFactor: headHazardScaleFactor,
        distanceThreshold: headHazardDistanceMeters
      })
    : null;
  return {
    width,
    height,
    frameWidth,
    frameHeight,
    frameId,
    capturedAt,
    pose,
    depthSamples: samples,
    groundPlane,
    headHazardRegion,
    brightness,
    transfer: []
  };
}

function median(values) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function percentile(values, ratio) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * ratio))];
}

function findHeadHazardRegion({
  depth,
  width,
  height,
  frameWidth,
  frameHeight,
  roi,
  boxes,
  scaleFactor,
  distanceThreshold
}) {
  const left = Math.max(0, Math.floor(roi.x * width / frameWidth));
  const top = Math.max(0, Math.floor(roi.y * height / frameHeight));
  const right = Math.min(width, Math.ceil((roi.x + roi.width) * width / frameWidth));
  const bottom = Math.min(height, Math.ceil((roi.y + roi.height) * height / frameHeight));
  const sampleStep = HEAD_HAZARD_SAMPLE_STEP;
  const gridWidth = Math.ceil((right - left) / sampleStep);
  const gridHeight = Math.ceil((bottom - top) / sampleStep);
  if (gridWidth < 1 || gridHeight < 1) return null;

  const sampleDepth = new Float32Array(gridWidth * gridHeight);
  const valid = new Uint8Array(gridWidth * gridHeight);
  const validValues = [];
  let validCount = 0;
  for (let gridY = 0; gridY < gridHeight; gridY++) {
    for (let gridX = 0; gridX < gridWidth; gridX++) {
      const depthX = Math.min(right - 1, left + gridX * sampleStep + 1);
      const depthY = Math.min(bottom - 1, top + gridY * sampleStep + 1);
      const frameX = (depthX / width) * frameWidth;
      const frameY = (depthY / height) * frameHeight;
      if (boxes.some(({ bbox: [x, y, boxWidth, boxHeight] }) =>
        frameX >= x && frameX <= x + boxWidth && frameY >= y && frameY <= y + boxHeight)) {
        continue;
      }
      const value = depth[depthY * width + depthX];
      if (!Number.isFinite(value) || value <= 0) continue;
      const index = gridY * gridWidth + gridX;
      sampleDepth[index] = value;
      valid[index] = 1;
      validValues.push(value);
      validCount++;
    }
  }
  if (validCount < 8) return null;

  const metric = Number.isFinite(scaleFactor) && scaleFactor > 0
    && Number.isFinite(distanceThreshold) && distanceThreshold > 0;
  const backgroundMedian = median(validValues);
  const threshold = metric
    ? scaleFactor / distanceThreshold
    : backgroundMedian * HEAD_HAZARD_RELATIVE_DEPTH_RATIO;
  if (!Number.isFinite(threshold) || threshold <= 0) return null;

  const visited = new Uint8Array(sampleDepth.length);
  const queue = new Int32Array(sampleDepth.length);
  const minimumRegionCells = Math.max(8, Math.ceil(validCount * HEAD_HAZARD_MIN_AREA_RATIO));
  let largestRegion = null;
  for (let start = 0; start < sampleDepth.length; start++) {
    if (!valid[start] || visited[start] || sampleDepth[start] < threshold) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = start;
    visited[start] = 1;
    let area = 0;
    let minX = gridWidth;
    let minY = gridHeight;
    let maxX = -1;
    let maxY = -1;
    while (head < tail) {
      const current = queue[head++];
      const x = current % gridWidth;
      const y = Math.floor(current / gridWidth);
      area++;
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
      for (let offsetY = -1; offsetY <= 1; offsetY++) {
        for (let offsetX = -1; offsetX <= 1; offsetX++) {
          if (!offsetX && !offsetY) continue;
          const nextX = x + offsetX;
          const nextY = y + offsetY;
          if (nextX < 0 || nextY < 0 || nextX >= gridWidth || nextY >= gridHeight) continue;
          const next = nextY * gridWidth + nextX;
          if (!valid[next] || visited[next] || sampleDepth[next] < threshold) continue;
          visited[next] = 1;
          queue[tail++] = next;
        }
      }
    }
    if (area < minimumRegionCells || (largestRegion && area <= largestRegion.area)) continue;
    const roiX = left + minX * sampleStep;
    const roiY = top + minY * sampleStep;
    const roiRight = Math.min(right, left + (maxX + 1) * sampleStep);
    const roiBottom = Math.min(bottom, top + (maxY + 1) * sampleStep);
    largestRegion = {
      area,
      bbox: [
        roiX * frameWidth / width,
        roiY * frameHeight / height,
        (roiRight - roiX) * frameWidth / width,
        (roiBottom - roiY) * frameHeight / height
      ],
      areaRatio: area / validCount,
      mode: metric ? 'metric' : 'relative'
    };
  }
  return largestRegion;
}

function fitGroundPlane({
  depth, width, height, frameWidth, frameHeight, frameId,
  boxes, groundBoundaryY, pose, focalLengthX, focalLengthY
}) {
  const points = [];
  const stride = Math.max(6, Math.floor(Math.min(width, height) / 28));
  const centerX = (width - 1) / 2;
  const centerY = (height - 1) / 2;
  const scaleX = frameWidth / width;
  const scaleY = frameHeight / height;
  const rollSlope = Math.tan((pose?.rollDeg || 0) * Math.PI / 180);
  const scaledBoxes = boxes.map(entry => {
    const [x, y, boxWidth, boxHeight] = Array.isArray(entry) ? entry : entry.bbox;
    return [
      x / scaleX - 3, y / scaleY - 3,
      (x + boxWidth) / scaleX + 3, (y + boxHeight) / scaleY + 3
    ];
  });
  const boundary = groundBoundaryY * height / frameHeight;

  for (let row = Math.max(0, Math.floor(boundary)); row < height; row += stride) {
    for (let col = 0; col < width; col += stride) {
      const rolledBoundary = boundary + rollSlope * (col - centerX);
      if (row < rolledBoundary) continue;
      if (scaledBoxes.some(([left, top, right, bottom]) =>
        col >= left && col <= right && row >= top && row <= bottom)) continue;
      const disparity = depth[row * width + col];
      if (!Number.isFinite(disparity) || disparity <= 0) continue;
      const z = 1 / disparity;
      if (!Number.isFinite(z) || z <= 0) continue;
      const u = (col - centerX) * scaleX;
      const v = (row - centerY) * scaleY;
      points.push({
        x: u * z / focalLengthX,
        y: v * z / focalLengthY,
        z,
        u: col,
        v: row
      });
    }
  }
  if (points.length < 20) return null;

  const orderedZ = points.map(point => point.z).sort((a, b) => a - b);
  const medianZ = orderedZ[Math.floor(orderedZ.length / 2)];
  const threshold = Math.max(1e-6, medianZ * 0.015);
  let bestInliers = [];
  let seed = (frameId >>> 0) || 1;
  const randomIndex = max => {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return seed % max;
  };
  for (let iteration = 0; iteration < 100; iteration++) {
    const first = points[randomIndex(points.length)];
    let second = points[randomIndex(points.length)];
    let third = points[randomIndex(points.length)];
    if (first === second || first === third || second === third) continue;
    const candidate = planeFromPoints(first, second, third);
    if (!candidate || Math.abs(candidate.normal.y) < 0.45) continue;
    const inliers = points.filter(point =>
      Math.abs(dot(candidate.normal, point) + candidate.offset) <= threshold);
    if (inliers.length > bestInliers.length) bestInliers = inliers;
  }
  if (bestInliers.length < 15) return null;

  const plane = refinePlane(bestInliers);
  if (!plane || Math.abs(plane.normal.y) < 0.45) return null;
  const residuals = bestInliers.map(point => Math.abs(dot(plane.normal, point) + plane.offset));
  const rms = Math.sqrt(residuals.reduce((sum, value) => sum + value * value, 0) / residuals.length);
  const inlierRatio = bestInliers.length / points.length;
  const xSpan = (Math.max(...bestInliers.map(point => point.u)) - Math.min(...bestInliers.map(point => point.u))) / width;
  const ySpan = (Math.max(...bestInliers.map(point => point.v)) - Math.min(...bestInliers.map(point => point.v))) / height;
  const coverage = xSpan * ySpan;
  const maximumResidual = threshold * 1.25;
  if (bestInliers.length < 20 || inlierRatio < 0.3 || xSpan < 0.3 || ySpan < 0.04
    || coverage < 0.015 || rms > maximumResidual) return null;

  const confidence = Math.max(0, Math.min(1,
    inlierRatio * Math.min(1, bestInliers.length / 50)
    * Math.min(1, coverage / 0.08)
    * Math.max(0, 1 - rms / maximumResidual)
  ));
  return {
    normal: plane.normal,
    offset: plane.offset,
    confidence,
    rms,
    inlierRatio,
    coverage,
    support: bestInliers.length
  };
}

function dot(first, second) {
  return first.x * second.x + first.y * second.y + first.z * second.z;
}

function planeFromPoints(first, second, third) {
  const ab = { x: second.x - first.x, y: second.y - first.y, z: second.z - first.z };
  const ac = { x: third.x - first.x, y: third.y - first.y, z: third.z - first.z };
  const normal = {
    x: ab.y * ac.z - ab.z * ac.y,
    y: ab.z * ac.x - ab.x * ac.z,
    z: ab.x * ac.y - ab.y * ac.x
  };
  const magnitude = Math.hypot(normal.x, normal.y, normal.z);
  if (magnitude < 1e-6) return null;
  normal.x /= magnitude;
  normal.y /= magnitude;
  normal.z /= magnitude;
  return { normal, offset: -dot(normal, first) };
}

function refinePlane(points) {
  const center = points.reduce((sum, point) => ({
    x: sum.x + point.x / points.length,
    y: sum.y + point.y / points.length,
    z: sum.z + point.z / points.length
  }), { x: 0, y: 0, z: 0 });
  const covariance = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (const point of points) {
    const delta = [point.x - center.x, point.y - center.y, point.z - center.z];
    for (let row = 0; row < 3; row++) {
      for (let col = 0; col < 3; col++) {
        covariance[row][col] += delta[row] * delta[col];
      }
    }
  }
  const vectors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let iteration = 0; iteration < 12; iteration++) {
    let p = 0;
    let q = 1;
    if (Math.abs(covariance[0][2]) > Math.abs(covariance[p][q])) {
      p = 0;
      q = 2;
    }
    if (Math.abs(covariance[1][2]) > Math.abs(covariance[p][q])) {
      p = 1;
      q = 2;
    }
    if (Math.abs(covariance[p][q]) < 1e-10) break;
    const angle = 0.5 * Math.atan2(2 * covariance[p][q], covariance[q][q] - covariance[p][p]);
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    for (let index = 0; index < 3; index++) {
      if (index === p || index === q) continue;
      const first = covariance[index][p];
      const second = covariance[index][q];
      covariance[index][p] = covariance[p][index] = cosine * first - sine * second;
      covariance[index][q] = covariance[q][index] = sine * first + cosine * second;
    }
    const pp = covariance[p][p];
    const qq = covariance[q][q];
    const pq = covariance[p][q];
    covariance[p][p] = cosine * cosine * pp - 2 * sine * cosine * pq + sine * sine * qq;
    covariance[q][q] = sine * sine * pp + 2 * sine * cosine * pq + cosine * cosine * qq;
    covariance[p][q] = covariance[q][p] = 0;
    for (let row = 0; row < 3; row++) {
      const first = vectors[row][p];
      const second = vectors[row][q];
      vectors[row][p] = cosine * first - sine * second;
      vectors[row][q] = sine * first + cosine * second;
    }
  }
  let smallest = 0;
  if (covariance[1][1] < covariance[smallest][smallest]) smallest = 1;
  if (covariance[2][2] < covariance[smallest][smallest]) smallest = 2;
  const normal = { x: vectors[0][smallest], y: vectors[1][smallest], z: vectors[2][smallest] };
  const magnitude = Math.hypot(normal.x, normal.y, normal.z);
  if (magnitude < 1e-6) return null;
  normal.x /= magnitude;
  normal.y /= magnitude;
  normal.z /= magnitude;
  return { normal, offset: -dot(normal, center) };
}

function classWiseNms(predictions, iouThreshold) {
  const kept = [];
  for (const className of new Set(predictions.map(item => item.class))) {
    const remaining = predictions
      .filter(item => item.class === className)
      .sort((a, b) => b.score - a.score);
    while (remaining.length) {
      const current = remaining.shift();
      kept.push(current);
      const [x, y, width, height] = current.bbox;
      const area = width * height;
      for (let index = remaining.length - 1; index >= 0; index--) {
        const [otherX, otherY, otherWidth, otherHeight] = remaining[index].bbox;
        const intersectionWidth = Math.max(0, Math.min(x + width, otherX + otherWidth) - Math.max(x, otherX));
        const intersectionHeight = Math.max(0, Math.min(y + height, otherY + otherHeight) - Math.max(y, otherY));
        const intersection = intersectionWidth * intersectionHeight;
        const union = area + otherWidth * otherHeight - intersection;
        if (union > 0 && intersection / union > iouThreshold) remaining.splice(index, 1);
      }
    }
  }
  return kept.sort((a, b) => b.score - a.score);
}
