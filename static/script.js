const $ = id => document.getElementById(id);
const configuration = window.OBJECT_DETECTOR_CONFIG || {};
const hostedMode = configuration.hosted || document.body.dataset.hosted === 'true';
const apiBaseUrl = (configuration.apiBaseUrl || '').replace(/\/+$/, '');
let file = null, previewUrl = null, busy = false;
const elements = ['analyze', 'clear', 'file', 'another'];

async function apiFetch(path, options = {}) {
  if (configuration.hosted && !apiBaseUrl) throw new Error('The analysis service is not configured yet.');
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 120000);
  try {
    return await fetch(`${apiBaseUrl}${path}`, { ...options, signal: controller.signal });
  } catch (err) {
    throw new Error(err.name === 'AbortError'
      ? 'Analysis took too long. Please try again in a moment.'
      : 'Could not reach the analysis server. Please try again in a moment.');
  } finally { clearTimeout(timeout); }
}

function error(message) {
  $('error').textContent = message;
  $('error').hidden = !message;
}
function resetResults() {
  $('results').hidden = true;
  $('processed').hidden = true;
  $('processed').removeAttribute('src');
  $('processed-empty').hidden = false;
  ['total', 'human', 'animal', 'nonliving', 'unknown'].forEach(id => $(id).textContent = '—');
  $('counts').replaceChildren();
  $('detections').replaceChildren();
  const row = $('detections').insertRow();
  const cell = row.insertCell();
  cell.colSpan = 3; cell.className = 'table-empty';
  cell.textContent = 'Your detection results will appear here.';
  $('result-message').textContent = 'Upload an image to begin.';
}
function chooseFile(chosen) {
  if (busy || !chosen) return;
  error('');
  if (!/\.(jpe?g|png)$/i.test(chosen.name) || chosen.size > 30 * 1024 * 1024) {
    error('Choose a JPG or PNG image up to 30 MB.'); return;
  }
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  resetResults(); file = chosen;
  previewUrl = URL.createObjectURL(file);
  $('original').src = previewUrl; $('original').hidden = false;
  $('original-empty').hidden = true; $('filename').textContent = file.name;
  $('analyze').disabled = false; $('clear').disabled = false;
  $('result-message').textContent = 'Image ready to analyze.';
}
$('original').addEventListener('error', () => { clearImage(); error('This file cannot be decoded as an image.'); });
$('file').addEventListener('change', event => chooseFile(event.target.files[0]));
const drop = $('drop-zone');
['dragover', 'dragenter'].forEach(name => drop.addEventListener(name, event => { event.preventDefault(); if (!busy) drop.classList.add('dragging'); }));
['dragleave', 'drop'].forEach(name => drop.addEventListener(name, event => { event.preventDefault(); drop.classList.remove('dragging'); }));
drop.addEventListener('drop', event => chooseFile(event.dataTransfer.files[0]));
function clearImage() {
  if (busy) return;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  file = null; previewUrl = null; $('file').value = '';
  $('original').hidden = true; $('original').removeAttribute('src');
  $('original-empty').hidden = false; $('filename').textContent = 'No image selected';
  $('analyze').disabled = true; $('clear').disabled = true;
  resetResults(); error('');
}
$('clear').addEventListener('click', clearImage);
$('another').addEventListener('click', () => $('file').click());
async function imageForUpload() {
  if (!hostedMode) return { blob: file, name: file.name };
  // The user's original preview stays intact. Send a smaller copy to keep
  // memory use practical on the free backend, including large camera photos.
  await $('original').decode();
  const width = $('original').naturalWidth, height = $('original').naturalHeight;
  if (width * height > 100000000) throw new Error('Choose a photo up to 100 megapixels.');
  const scale = Math.min(1, 2560 / Math.max(width, height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  const context = canvas.getContext('2d');
  context.fillStyle = '#ffffff'; context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage($('original'), 0, 0, canvas.width, canvas.height);
  const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.92));
  canvas.width = canvas.height = 0;
  if (!blob) throw new Error('This photo could not be prepared. Try another JPG or PNG.');
  return { blob, name: 'photo.jpg' };
}
$('analyze').addEventListener('click', async () => {
  if (!file || busy) return;
  busy = true; error(''); resetResults(); $('loading').hidden = false;
  elements.forEach(id => $(id).disabled = true);
  try {
    const upload = await imageForUpload();
    const form = new FormData(); form.append('image', upload.blob, upload.name);
    const response = await apiFetch('/detect', { method: 'POST', body: form });
    if (!response.headers.get('content-type')?.includes('application/json')) {
      throw new Error('The analysis server is unavailable. Please try again in a moment.');
    }
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Analysis failed.');
    $('processed').src = data.processed_image; $('processed').hidden = false;
    $('processed-empty').hidden = true;
    $('total').textContent = data.total;
    $('results').hidden = false;
    for (const [category, id] of Object.entries({ Human: 'human', Animal: 'animal', 'Non-living': 'nonliving', Unknown: 'unknown' })) $(id).textContent = data.category_counts[category];
    $('result-message').textContent = data.message;
    for (const [label, count] of Object.entries(data.object_counts)) {
      const chip = document.createElement('span'); chip.className = 'chip';
      chip.textContent = `${label} × ${count}`; $('counts').append(chip);
    }
    $('detections').replaceChildren();
    for (const detection of data.detections) {
      const row = $('detections').insertRow();
      [detection.label, detection.category, ({ matched: 'Models agree', reclassified: 'Label updated', uncertain: 'Uncertain', unavailable: 'Not available', not_applicable: 'Not applicable' })[detection.verification?.status] || 'Not available'].forEach(value => row.insertCell().textContent = value);
    }
    if (!data.total) {
      const cell = $('detections').insertRow().insertCell(); cell.colSpan = 3;
      cell.className = 'table-empty'; cell.textContent = data.message;
    }
  } catch (err) { error(err.message); $('result-message').textContent = 'Analysis could not be completed.'; }
  finally { busy = false; $('loading').hidden = true; elements.forEach(id => $(id).disabled = false); }
});
async function checkModel() {
  try {
    const health = await apiFetch('/health');
    $('status').textContent = health.ok ? 'Ready' : 'Setup needed';
  } catch { $('status').textContent = 'Analysis service unavailable'; }
}
checkModel();
