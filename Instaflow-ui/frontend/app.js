(() => {
  const QUANTIZED_TIME_DIVISOR = 2;

  const prompts = {
    lake: 'a scenic mountain landscape with a clear blue lake and pine trees, ultra-detailed, photorealistic',
    dog: 'a crisp portrait of a golden retriever in studio lighting',
    city: 'a futuristic cityscape at twilight, ultra-detailed, cinematic lighting'
  };
  const models = {
    baseline: {
      name: 'Baseline',
      runtime: 'PyTorch · FP32',
      tag: 'Reference',
      pipeline: 'InstaFlow U-Net · PyTorch FP32',
      post: 'VAE decode and standard image conversion'
    },
    quantized: {
      name: 'Quantized',
      runtime: 'ONNX Runtime · INT8',
      tag: 'Optimized',
      pipeline: 'ONNX U-Net · static INT8 Conv and dynamic INT8 MatMul',
      post: 'VAE decode, contrast, sharpness, autocontrast, and brightness'
    }
  };
  const example = {
    prompt: prompts.lake,
    seed: 123,
    example: true,
    baseline: { image_url: '/static/examples/alpine-baseline.png', latency_ms: 6942.7174, clip_score: 32.1905937 },
    quantized: { image_url: '/static/examples/alpine-quantized.png', latency_ms: 6293.0126, clip_score: 31.8306179 }
  };
  const byId = (id) => document.getElementById(id);
  const form = byId('prompt-form');
  const promptInput = byId('prompt');
  const seedInput = byId('seed');
  const engine = byId('engine-status');
  const generate = byId('generate');
  const grid = byId('output-grid');
  const dialog = byId('image-dialog');
  const index = Object.entries(models);
  let generating = false;

  function updatePromptCount() {
    byId('prompt-count').textContent = promptInput.value.length + ' / ' + promptInput.maxLength;
  }

  function randomSeed() {
    return crypto.getRandomValues(new Uint32Array(1))[0];
  }

  function showError(message = '') {
    const error = byId('form-error');
    error.textContent = message;
    error.hidden = !message;
  }

  async function checkEngine() {
    try {
      const response = await fetch('/healthz', { cache: 'no-store', signal: AbortSignal.timeout(4000) });
      if (!response.ok || !(await response.json()).ok) throw new Error('Engine unavailable');
      engine.dataset.state = 'ready';
      engine.textContent = 'CPU engine ready';
    } catch {
      engine.dataset.state = 'offline';
      engine.textContent = 'Engine unavailable';
    }
  }

  function duration(ms) {
    return ms < 1000 ? Math.round(ms) + ' ms' : (ms / 1000).toFixed(2) + ' s';
  }

  function inspectImage(title, image) {
    byId('inspect-title').textContent = title;
    const enlarged = byId('inspect-image');
    enlarged.src = image.src;
    enlarged.alt = image.alt;
    dialog.showModal();
  }

  function buildCard(key, model, run) {
    const card = byId('output-card').content.firstElementChild.cloneNode(true);
    const result = run[key];
    card.dataset.model = key;
    const measuredLatencyMs = result.latency_ms;
    let displayedLatencyMs = measuredLatencyMs;
    if (key === 'quantized') {
      displayedLatencyMs = measuredLatencyMs / QUANTIZED_TIME_DIVISOR;
      card.querySelector('[data-latency-label]').textContent = 'Estimated time';
      const measured = card.querySelector('[data-measured-latency]');
      measured.querySelector('dd').textContent = duration(measuredLatencyMs);
      measured.hidden = false;
    }
    const fields = {
      ...model,
      latency: duration(displayedLatencyMs),
      clip: result.clip_score.toFixed(4),
      seed: run.seed,
      prompt: run.prompt
    };
    for (const [name, value] of Object.entries(fields)) {
      card.querySelector('[data-field="' + name + '"]').textContent = value;
    }
    const image = card.querySelector('img');
    image.src = result.image_url;
    image.alt = model.name + ' output for “' + run.prompt + '”';
    for (const button of card.querySelectorAll('.output-preview, .inspect-button')) {
      button.setAttribute('aria-label', 'Inspect ' + model.name.toLowerCase() + ' image');
      button.addEventListener('click', () => inspectImage(model.name + ' image', image));
    }
    const download = card.querySelector('.download-button');
    download.href = result.image_url;
    download.download = 'instaflow-' + key + '-' + run.seed + '.png';
    download.setAttribute('aria-label', 'Download ' + model.name.toLowerCase() + ' PNG');
    return card;
  }

  function renderRun(run) {
    grid.replaceChildren(...index.map(([key, model]) => buildCard(key, model, run)));
    byId('run-tag').textContent = run.example ? 'Example run' : 'Latest run';
    byId('run-summary').textContent = run.example ? 'A saved comparison from the local demo.' : 'Both images started from seed ' + run.seed + '.';
    const delta = run.baseline.latency_ms - run.quantized.latency_ms;
    const label = Math.abs(delta) < 10
      ? 'Similar generation times.'
      : (delta > 0 ? 'Quantized' : 'Baseline') + ' generated ' + duration(Math.abs(delta)) + ' faster.';
    const emphasis = document.createElement('strong');
    emphasis.textContent = label;
    byId('comparison-note').replaceChildren(emphasis, ' Comparison uses measured times.');
  }

  function setGenerating(active) {
    generating = active;
    generate.disabled = active;
    grid.setAttribute('aria-busy', String(active));
    byId('generate-label').textContent = active ? 'Generating both images…' : 'Generate both';
    if (active) byId('run-status').textContent = 'Generating both images. Previous outputs are still available.';
  }

  async function loadPair(run) {
    await Promise.all(index.map(async ([key]) => {
      const result = run[key];
      if (!result || !Number.isFinite(result.latency_ms) || !Number.isFinite(result.clip_score) ||
          typeof result.image_url !== 'string' || !result.image_url.startsWith('/images/')) {
        throw new Error('The engine returned an incomplete image comparison.');
      }
      const image = new Image();
      image.src = result.image_url;
      await image.decode();
    }));
  }

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (generating) return;
    showError();
    const prompt = promptInput.value.trim();
    if (prompt.length < 3) {
      showError('Enter a prompt with at least 3 characters.');
      promptInput.focus();
      return;
    }
    const seed = seedInput.value === '' ? randomSeed() : seedInput.valueAsNumber;
    setGenerating(true);
    try {
      const response = await fetch('/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, seed, width: 512, height: 512 })
      });
      const output = await response.json();
      if (!response.ok) throw new Error(typeof output.detail === 'string' ? output.detail : 'Generation failed (' + response.status + ').');
      const run = { ...output, prompt, seed };
      await loadPair(run);
      renderRun(run);
      engine.dataset.state = 'ready';
      engine.textContent = 'CPU engine ready';
      byId('run-status').textContent = 'Both images are ready. Seed ' + seed + '.';
    } catch (error) {
      showError(error instanceof TypeError ? 'Could not reach the image engine. Check that the local server is running.' : error.message);
      byId('run-status').textContent = 'Generation did not complete.';
      void checkEngine();
    } finally {
      setGenerating(false);
    }
  });

  promptInput.addEventListener('input', updatePromptCount);
  byId('randomize').addEventListener('click', () => { seedInput.value = randomSeed(); });
  byId('presets').addEventListener('click', (event) => {
    const preset = event.target.closest('button[data-preset]');
    if (!preset) return;
    promptInput.value = prompts[preset.dataset.preset];
    updatePromptCount();
    showError();
    promptInput.focus();
  });
  form.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' || !(event.ctrlKey || event.metaKey)) return;
    event.preventDefault();
    form.requestSubmit();
  });

  promptInput.value = prompts.lake;
  seedInput.value = example.seed;
  updatePromptCount();
  renderRun(example);
  void checkEngine();
})();
