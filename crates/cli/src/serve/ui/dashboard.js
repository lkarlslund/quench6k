/* quench6k telemetry. Charts/history stay outside Alpine's reactive proxy. */
'use strict';
document.addEventListener('alpine:init', () => {
  Alpine.data('dashboard', () => {
    const charts = {};
    const tabs = ['live', 'history', 'models', 'memory'];
    const currentTab = () => tabs.find(name => location.hash === '#' + name) || 'live';
    const tabRanges = { live: 900, history: 86400, models: 60, memory: 60 };
    let samples = [];
    let timer = null;
    let resizeObserver = null;
    let inFlight = false;
    let controller = null;
    let disposed = false;
    let since = 0;
    let serverStart = null;
    let zoomWindow = null;
    let inspectionDomain = null;
    let renderDomain = null;
    let applyingOptions = false;
    let chartGroup = null;
    let healthTimer = null;
    let usageTimer = null;
    let usageInFlight = false;
    const sum = values => (values || []).reduce((a, b) => a + b, 0);
    const formatter = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
    return {
      tabs, tab: currentTab(), range: tabRanges[currentTab()], visibleRange: '', rangeReady: false, usageError: '',
      server: {}, session: {}, totals: {}, periodTotals: {}, slots: [], queued: 0, paused: false, error: '',
      lastUpdated: 0, zoomed: false, outputRate: 0, prefillRate: 0, hasTraffic: false,
      models: [], loadedModel: '', pick: '', switching: false, switchError: '', switchNotice: '', modelUsage: [],
      memory: null, freeing: false, freeStatus: '', freeError: '', showLimits: false, limitGib: '', limitMinutes: '', limitsEdited: false, savingLimits: false, limitsStatus: '',
      hiddenSlots: [], colors: ['#ff966b', '#79adff', '#65d5ab', '#c3a1ff', '#ffc579', '#6ed8de', '#ef9bc1', '#b6d887'],
      ranges: [{ label: '5m', seconds: 300 }, { label: '15m', seconds: 900 }, { label: '1h', seconds: 3600 }, { label: '1d', seconds: 86400 }, { label: '7d', seconds: 604800 }, { label: '31d', seconds: 2678400 }],
      get showCharts() { return this.tab === 'live' || this.tab === 'history'; },
      get rangeOptions() {
        const limit = this.tab === 'history' ? this.server.history_seconds || Infinity : 3600;
        return this.ranges.filter(o => o.seconds <= limit);
      },
      selectTab(name) {
        if (name === this.tab) return;
        history.pushState(null, '', '#' + name);
        this.readTab();
      },
      navigateTabs(event) {
        const i = tabs.indexOf(this.tab);
        const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[event.key];
        if (next === undefined) return;
        event.preventDefault();
        this.selectTab(tabs[(next + tabs.length) % tabs.length]);
        document.getElementById('tab-' + this.tab).focus();
      },
      readTab() {
        this.tab = currentTab();
        this.setRange(tabRanges[this.tab]);
        this.$nextTick(() => this.initCharts());
        if (this.models.length) this.fetchUsage();
      },
      get chartSlots() {
        const count = Math.max(this.slots.length, ...samples.map(s => Math.max(s.output_tps.length, s.prefill_tps.length)));
        return Array.from({ length: count }, (_, id) => ({ id }));
      },
      slotColor(id) { return this.colors[id] || 'hsl(' + ((id * 137.508) % 360) + ',65%,68%)'; },
      get historyLabel() { return !this.rangeReady ? '' : this.range <= 3600 ? '1 s live · 1 min archived samples' : (this.server.sample_interval_ms / 60000) + ' min averages · peak concurrency'; },
      get connectionLabel() { return this.paused ? 'Paused' : this.error ? 'Reconnecting' : this.lastUpdated ? 'Connected' : 'Connecting'; },
      get active() { return this.slots.filter(s => s.phase === 'prefill' || s.phase === 'decode').length; },
      get availableSlots() { return this.slots.filter(s => s.phase !== 'unavailable').length; },
      get failedSlots() { return this.slots.some(s => s.phase === 'error'); },
      get totalKv() { return sum(this.slots.map(s => s.kv_bytes)); },
      /* Device memory, one segment per category; every byte of the device is in exactly one. */
      get memorySegments() {
        const m = this.memory;
        if (!m?.loaded) return [];
        const c = m.categories;
        const segments = [
          { key: 'weights', label: 'Weights', color: '#c3a1ff', bytes: c.weights, help: 'What the model load keeps on the device: weights, drafter or MTP head, vision tower' },
          { key: 'buffers', label: 'Working buffers', color: '#6ed8de', bytes: c.buffers, help: 'Workspaces, per-slot fixed state, samplers: everything else this process allocated' },
          { key: 'running', label: 'Running requests', color: '#65d5ab', bytes: c.running_contexts, help: 'Context memory of slots running a request' },
          { key: 'idle', label: 'Idle contexts', color: '#ff966b', bytes: c.idle_contexts, help: 'Conversations idle slots keep for their next turn' },
          { key: 'snapshots', label: 'Snapshots', color: '#ffc579', bytes: c.snapshots, help: 'Recurrent-state snapshots along the conversations (prefix reuse points)' },
          { key: 'other', label: 'Other / unattributed', color: '#7c8a99', bytes: c.other, help: 'CUDA context, kernels, CUDA graphs, allocation rounding, and other processes' },
          { key: 'free', label: 'Free', color: '#2a3138', bytes: c.free, help: 'Free device memory' },
        ].filter(seg => seg.bytes > 0 || ['weights', 'idle', 'free'].includes(seg.key));
        const total = m.device.total || 1;
        return segments.map(seg => ({ ...seg, share: 100 * seg.bytes / total }));
      },
      get idleBytes() { return this.memory?.loaded ? sum(this.memory.slots.filter(s => !s.running).map(s => s.kv_bytes + s.snapshot_bytes)) : 0; },
      get limitsActive() { const l = this.memory?.limits; return !!l && (l.idle_context_gib !== null || l.idle_context_minutes !== null); },
      get memoryNote() {
        const m = this.memory;
        if (!m?.loaded) return '';
        if (m.freeing !== 'store') return 'This model keeps no context store: freeing drops idle conversations, and their next turn is prefilled again.';
        const st = m.store;
        return 'Freeing moves idle conversations to the context store (host memory' + (st.disk ? ', then disk' : '') + '); the next turn reloads retained snapshots. Contexts that do not fit are dropped. Store: ' + st.entries + ' contexts, ' + this.bytes(st.host_bytes) + ' of ' + this.bytes(st.host_limit) + ' host' + (st.disk ? ', ' + this.bytes(st.disk_bytes) + ' on disk' : '') + '.';
      },
      get limitsHelp() {
        const l = this.memory?.limits;
        if (!l) return '';
        const show = (gib, min) => (gib === null ? 'no cap' : this.number(gib) + ' GiB') + ', ' + (min === null ? 'never' : this.number(min) + ' min');
        return 'Idle conversations beyond the cap (least recently used first) or idle longer than the time leave device memory' + (this.memory.freeing === 'store' ? ' for the context store' : ' and are dropped') + '. Empty: no limit. ' + (l.saved ? 'Set here and saved for this model; server defaults: ' + show(l.defaults.idle_context_gib, l.defaults.idle_context_minutes) + '.' : 'Server defaults (command line).') + (this.limitsStatus ? ' ' + this.limitsStatus : '');
      },
      snapshotBytes(id) { return this.memory?.slots?.[id]?.snapshot_bytes || 0; },
      slotFreeable(id) { const s = this.memory?.slots?.[id]; return !!s && !s.running && s.kv_bytes + s.snapshot_bytes > 0; },
      async fetchMemory() {
        try {
          const response = await fetch('/v1/memory', { cache: 'no-store' });
          if (!response.ok) { this.memory = null; return; }
          this.applyMemory(await response.json());
        } catch (e) { /* the stats poll reports connection errors */ }
      },
      applyMemory(memory) {
        this.memory = memory;
        if (!this.limitsEdited) {
          const l = memory.limits;
          this.limitGib = l.idle_context_gib === null ? '' : +l.idle_context_gib.toFixed(2);
          this.limitMinutes = l.idle_context_minutes === null ? '' : +l.idle_context_minutes.toFixed(2);
        }
      },
      async freeContexts(slot) {
        const store = this.memory?.freeing === 'store';
        const what = slot === null ? 'every idle conversation' : 'the conversation of slot ' + (slot + 1);
        if (!store && !confirm('This model keeps no context store: ' + what + ' will be dropped from GPU memory, and its next turn prefilled again. Drop it?')) return;
        this.freeing = true;
        this.freeError = '';
        this.freeStatus = store ? 'Moving to the context store…' : 'Dropping…';
        try {
          const response = await fetch('/v1/memory/free', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(slot === null ? {} : { slot }) });
          const data = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error(data.error?.message || 'HTTP ' + response.status);
          if (data.memory) this.applyMemory(data.memory);
          const n = data.freed.length;
          const stored = data.freed.filter(f => f.stored !== null).length;
          this.freeStatus = n === 0 ? 'Nothing to free.' : (stored ? 'Moved ' + stored + ' to the store' + (n > stored ? ', dropped ' + (n - stored) : '') : 'Dropped ' + n) + ' (' + this.bytes(data.bytes) + ' freed).';
        } catch (e) {
          this.freeStatus = '';
          this.freeError = 'Freeing failed: ' + e.message;
        }
        this.freeing = false;
      },
      async saveLimits(reset) {
        const parse = value => value === '' || value === null ? null : Number(value);
        const body = reset ? { reset: true } : { idle_context_gib: parse(this.limitGib), idle_context_minutes: parse(this.limitMinutes) };
        if (!reset && [body.idle_context_gib, body.idle_context_minutes].some(v => v !== null && !(v >= 0))) { this.limitsStatus = 'Limits are numbers of at least 0, or empty for none.'; return; }
        this.savingLimits = true;
        try {
          const response = await fetch('/v1/memory/limits', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
          const data = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error(data.error?.message || 'HTTP ' + response.status);
          this.limitsEdited = false;
          this.limitsStatus = data.save_error ? 'Applied, but not saved: ' + data.save_error : 'Applied.';
          await this.fetchMemory();
        } catch (e) {
          this.limitsStatus = 'Not applied: ' + e.message;
        }
        this.savingLimits = false;
      },
      get cacheRate() { return this.session.prompt_tokens ? (100 * (this.session.cached_tokens || 0) / this.session.prompt_tokens).toFixed(1) : '0.0'; },
      get uptime() {
        if (!this.server.started_at || !this.lastUpdated) return '—';
        const seconds = Math.max(0, Math.floor((this.lastUpdated - this.server.started_at) / 1000));
        if (seconds >= 86400) return Math.floor(seconds / 86400) + 'd ' + Math.floor(seconds % 86400 / 3600) + 'h';
        if (seconds >= 3600) return Math.floor(seconds / 3600) + 'h ' + Math.floor(seconds % 3600 / 60) + 'm';
        return Math.floor(seconds / 60) + 'm ' + seconds % 60 + 's';
      },
      number(value) { return formatter.format(value || 0); },
      integer(value) { return Math.round(value || 0).toLocaleString(); },
      duration(ms) { const s = (ms || 0) / 1000; return !ms ? '—' : s < 90 ? this.number(s) + ' s' : s < 5400 ? Math.round(s / 60) + ' min' : this.number(s / 3600) + ' h'; },
      ago(ms) {
        if (!ms) return 'never';
        const s = (Date.now() - ms) / 1000;
        return s < 60 ? 'just now' : s < 3600 ? Math.round(s / 60) + ' min ago' : s < 172800 ? Math.round(s / 3600) + ' h ago' : new Date(ms).toLocaleDateString();
      },
      compact(value) { return new Intl.NumberFormat(undefined, { notation: 'compact', maximumFractionDigits: 1 }).format(value || 0); },
      bytes(value) {
        if (!value) return '0 B';
        const units = ['B', 'KiB', 'MiB', 'GiB'];
        const exponent = Math.min(3, Math.floor(Math.log(value) / Math.log(1024)));
        return this.number(value / 1024 ** exponent) + ' ' + units[exponent];
      },
      clock(value) { return new Date(value).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }); },
      phaseName(phase) { return ({ idle: 'Idle', prefill: 'Prefilling', decode: 'Generating', error: 'Error', unavailable: 'Unavailable' })[phase] || phase; },
      init() {
        this.$nextTick(() => {
          if (disposed) return;
          this.initCharts();
          this.poll();
          this.detectModels();
        });
      },
      // ECharts measures the containers on creation. A direct link can open a non-chart tab.
      initCharts() {
        if (disposed || !this.showCharts) return;
        if (!charts.output) {
          charts.output = echarts.init(this.$refs.outputChart, null, { renderer: 'canvas' });
          charts.prefill = echarts.init(this.$refs.prefillChart, null, { renderer: 'canvas' });
          charts.activity = echarts.init(this.$refs.activityChart, null, { renderer: 'canvas' });
          chartGroup = echarts.connect(Object.values(charts));
          Object.values(charts).forEach(chart => chart.on('datazoom', () => this.captureZoom(chart)));
          resizeObserver = new ResizeObserver(() => {
            if (this.showCharts) Object.values(charts).forEach(chart => chart.resize());
          });
          Object.values(charts).forEach(chart => resizeObserver.observe(chart.getDom()));
        }
        this.render();
      },
      /* Under serve-models, /health lists the catalog: offer loading another model or unloading this one,
         and follow it: once this model is no longer the one served (unloaded, or another one loading),
         reload: the address then shows the load's progress, and this model's dashboard again once loaded. */
      async detectModels() {
        clearTimeout(healthTimer);
        if (disposed) return;
        try {
          const health = await (await fetch('/health', { cache: 'no-store' })).json();
          if (!Array.isArray(health.models)) return; // a single-model server: no picker
          if (this.models.length && (health.state !== 'loaded' || health.model !== this.loadedModel)) { location.reload(); return; }
          if (!this.models.length) {
            this.loadedModel = health.model || '';
            this.pick = this.loadedModel;
            this.models = health.models;
            this.fetchUsage();
          }
          const w = health.switch;
          this.switchNotice = w ? w.model + ' is waiting: ' + w.waiting_for + ' ' + w.why + ' (switches after ' + Math.round(w.settle_secs) + ' s idle)' : '';
        } catch (e) { /* the stats poll reports connection errors */ }
        healthTimer = setTimeout(() => this.detectModels(), 2000);
      },
      /* Usage of every catalog model by name (serve-models); a single server's comes with /stats. */
      async fetchUsage() {
        clearTimeout(usageTimer);
        if (disposed || usageInFlight || this.tab !== 'models') return;
        usageInFlight = true;
        try {
          const response = await fetch('/usage', { cache: 'no-store' });
          if (!response.ok) throw new Error('HTTP ' + response.status);
          const usage = await response.json();
          this.modelUsage = usage.models || [];
          this.usageError = usage.entries?.some(e => e.error) ? 'Some models have no statistics available.' : '';
        } catch (e) { this.usageError = 'Could not refresh model usage. Retrying…'; }
        usageInFlight = false;
        if (!disposed && this.tab === 'models') usageTimer = setTimeout(() => this.fetchUsage(), 10000);
      },
      async switchModel(path, body) {
        this.switching = true;
        this.switchError = '';
        clearTimeout(timer);
        controller?.abort();
        try {
          const response = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
          if (response.ok) { history.replaceState(null, '', '/'); location.reload(); return; }
          const data = await response.json().catch(() => ({}));
          this.switchError = data.error?.message || 'HTTP ' + response.status;
        } catch (e) {
          this.switchError = 'The server does not answer';
        }
        this.switching = false;
        this.retry();
      },
      loadModel() { this.switchModel('/v1/load', { model: this.pick }); },
      unloadModel() { this.switchModel('/v1/unload'); },
      destroy() {
        disposed = true;
        clearTimeout(timer);
        clearTimeout(healthTimer);
        clearTimeout(usageTimer);
        controller?.abort();
        resizeObserver?.disconnect();
        if (chartGroup) echarts.disconnect(chartGroup);
        Object.values(charts).forEach(chart => chart.dispose());
      },
      setRange(seconds) {
        tabRanges[this.tab] = this.range = seconds;
        samples = [];
        since = 0;
        this.paused = false;
        this.rangeReady = false;
        this.followLive();
        // An old history scan must neither overwrite this tab nor delay it until the next poll.
        if (inFlight) controller.abort('range changed');
        else this.retry();
      },
      followLive() {
        zoomWindow = null;
        inspectionDomain = null;
        this.zoomed = false;
        this.render();
      },
      captureZoom(chart) {
        if (applyingOptions || !renderDomain) return;
        const option = chart.getOption();
        const zoom = option.dataZoom[0];
        if (zoom.start <= 0.001 && zoom.end >= 99.999) {
          this.followLive();
          return;
        }
        const [min, max] = renderDomain;
        const from = Number.isFinite(zoom.startValue) ? zoom.startValue : min + (max - min) * zoom.start / 100;
        const to = Number.isFinite(zoom.endValue) ? zoom.endValue : min + (max - min) * zoom.end / 100;
        if (!(to > from)) return;
        if (!inspectionDomain) inspectionDomain = [...renderDomain];
        zoomWindow = [from, to];
        this.zoomed = true;
        this.render();
      },
      toggleSlot(id) {
        this.hiddenSlots = this.hiddenSlots.includes(id) ? this.hiddenSlots.filter(i => i !== id) : [...this.hiddenSlots, id];
        this.render();
      },
      togglePause() {
        this.paused = !this.paused;
        if (!this.paused) this.retry();
      },
      retry() { clearTimeout(timer); this.poll(); },
      async poll() {
        if (disposed || inFlight) return;
        clearTimeout(timer);
        if (this.paused || document.hidden) {
          timer = setTimeout(() => this.poll(), 2000);
          return;
        }
        inFlight = true;
        controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 10000);
        try {
          const requestedRange = this.range;
          const response = await fetch('/stats?range=' + requestedRange + (since && requestedRange <= 3600 ? '&since=' + since : ''), { cache: 'no-store', signal: controller.signal });
          if (!response.ok) throw new Error('Server returned HTTP ' + response.status + '.');
          const data = await response.json();
          if (disposed || controller.signal.aborted || this.paused || requestedRange !== this.range) return;
          if (serverStart !== null && serverStart !== data.server.started_at) {
            // Incremental requests after a restart can contain only the latest samples. Re-bootstrap.
            samples = [];
            since = 0;
            zoomWindow = null;
            inspectionDomain = null;
            this.zoomed = false;
          }
          const restarted = serverStart !== null && serverStart !== data.server.started_at;
          serverStart = data.server.started_at;
          this.server = data.server;
          this.totals = data.totals;
          this.session = data.session_totals;
          if (this.range > this.server.history_seconds) {
            tabRanges[this.tab] = this.range = this.rangeOptions.at(-1).seconds;
          }
          if (!this.models.length) this.modelUsage = Object.entries(data.usage_by_model || {}).map(([name, t]) => ({ name, ...t }));
          this.slots = data.current.slots;
          this.queued = data.current.queued;
          this.lastUpdated = data.current.timestamp;
          this.rangeReady = true;
          this.error = '';
          const cutoff = this.lastUpdated - this.range * 1000;
          if (this.range > 3600) samples = [];
          samples = samples.filter(s => s.timestamp >= cutoff);
          for (const sample of data.samples) {
            if (!samples.length || sample.timestamp > samples[samples.length - 1].timestamp) samples.push(sample);
          }
          // Hard bound even if the host clock moves backwards.
          samples = samples.slice(-6000);
          since = restarted ? 0 : samples.length ? samples[samples.length - 1].timestamp : 0;
          if (this.tab === 'memory' || this.tab === 'live') this.fetchMemory();
          this.outputRate = sum(this.slots.map(s => s.output_tps));
          this.prefillRate = sum(this.slots.map(s => s.prefill_tps));
          this.render();
        } catch (error) {
          if (!disposed && controller.signal.reason !== 'range changed') this.error = error.name === 'AbortError' ? 'Refresh timed out. Retrying automatically.' : error.message;
        } finally {
          clearTimeout(timeout);
          const changed = controller.signal.reason === 'range changed';
          controller = null;
          inFlight = false;
          if (!disposed) timer = setTimeout(() => this.poll(), changed ? 0 : this.range > 3600 ? 30000 : 2000);
        }
      },
      render() {
        if (!this.showCharts) return;
        const liveEnd = this.lastUpdated || Date.now();
        const windowStart = liveEnd - this.range * 1000;
        const liveStart = samples.length ? Math.min(liveEnd - 60000, Math.max(windowStart, samples[0].timestamp)) : windowStart;
        const [start, end] = inspectionDomain || [liveStart, liveEnd];
        renderDomain = [start, end];
        const visible = samples.filter(s => s.timestamp >= start && s.timestamp <= end);
        const [countStart, countEnd] = zoomWindow || [start, end];
        const totals = {};
        for (const s of visible.filter(s => s.timestamp >= countStart && s.timestamp <= countEnd)) {
          for (const [key, value] of Object.entries(s.totals || {})) totals[key] = (totals[key] || 0) + value;
        }
        this.periodTotals = totals;
        if (this.tab === 'history') {
          const date = t => new Date(t).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' });
          this.visibleRange = date(countStart) + ' – ' + date(countEnd);
        }
        const plotSamples = [];
        for (const sample of visible) {
          const previous = plotSamples[plotSamples.length - 1];
          const interval = this.range > 3600 ? this.server.sample_interval_ms : previous?.seconds >= 20 ? 60000 : 1000;
          if (previous && sample.timestamp - previous.timestamp > interval * 1.5) plotSamples.push({ timestamp: previous.timestamp + interval, gap: true });
          plotSamples.push(sample);
        }
        this.hasTraffic = visible.some(s => sum(s.output_tps) > 0 || sum(s.prefill_tps) > 0);
        const zoom = showSlider => ['inside', 'slider'].map(type => ({
          id: 'time-' + type, type, xAxisIndex: 0, filterMode: 'filter',
          ...(zoomWindow ? { startValue: zoomWindow[0], endValue: zoomWindow[1], rangeMode: ['value', 'value'] } : { start: 0, end: 100, rangeMode: ['percent', 'percent'] }),
          ...(type === 'inside' ? { zoomOnMouseWheel: true, moveOnMouseMove: true, moveOnMouseWheel: false, throttle: 50 } : {
            show: showSlider, height: 18, bottom: 8, left: 58, right: 24,
            borderColor: '#39434e', backgroundColor: '#151a1f', fillerColor: '#79adff22',
            handleStyle: { color: '#68798a', borderColor: '#8d9dad' },
            textStyle: { color: '#929eab', fontSize: 9 }, labelFormatter: value => this.clock(value),
            dataBackground: { lineStyle: { color: '#516477' }, areaStyle: { color: '#354453' } },
          }),
        }));
        const base = (unit, integer = false, slider = false) => ({
          animation: false,
          textStyle: { fontFamily: 'Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif' },
          grid: { left: 58, right: 24, top: 16, bottom: slider ? 58 : 30 },
          dataZoom: zoom(slider),
          tooltip: { formatter: params => {
            const active = params.filter(p => Number(p.value?.[1]) > 0);
            if (!active.length) return '';
            return new Date(active[0].value[0]).toLocaleString() + '<br>' + active.map(p => p.marker + p.seriesName + ': ' + this.number(p.value[1]) + ' ' + unit).join('<br>');
          }, trigger: 'axis', confine: true, backgroundColor: '#23292f', borderColor: '#414b56', textStyle: { color: '#e0e7ef', fontSize: 11 }, axisPointer: { type: 'line', lineStyle: { color: '#647383' } }, valueFormatter: value => this.number(value) + ' ' + unit },
          xAxis: { type: 'time', min: start, max: end, boundaryGap: false, axisLine: { lineStyle: { color: '#363e47' } }, axisTick: { show: false }, axisLabel: { color: '#74818f', fontSize: 10, hideOverlap: true }, splitLine: { show: false } },
          yAxis: { type: 'value', min: 0, ...(integer ? { minInterval: 1 } : {}), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: '#74818f', fontSize: 10, formatter: value => this.compact(value) }, splitLine: { lineStyle: { color: '#2a3138', type: 'dashed' } } },
        });
        const throughput = key => this.chartSlots.filter(slot => !this.hiddenSlots.includes(slot.id)).map(slot => ({
          id: 'slot-' + slot.id, name: 'Slot ' + (slot.id + 1), type: 'line', stack: 'tokens', showSymbol: false,
          color: this.slotColor(slot.id), lineStyle: { width: 0 }, areaStyle: { opacity: 0.7 },
          emphasis: { focus: 'series' }, sampling: 'lttb', data: plotSamples.map(s => [s.timestamp, s.gap ? null : s[key][slot.id] || 0]),
        }));
        applyingOptions = true;
        try {
        if (charts.output) charts.output.setOption({ ...base('tok/s', false, true), series: throughput('output_tps') }, { notMerge: true, silent: true });
        if (charts.prefill) charts.prefill.setOption({ ...base('tok/s'), series: throughput('prefill_tps') }, { notMerge: true, silent: true });
        if (charts.activity) charts.activity.setOption({ ...base('requests', true), series: [
          { name: 'Generating', key: 'decoding', color: '#65d5ab', stack: 'active' },
          { name: 'Prefilling', key: 'prefilling', color: '#79adff', stack: 'active' },
          { name: 'Queued', key: 'queued', color: '#ffc579' },
        ].map(series => ({ name: series.name, type: 'line', step: 'end', showSymbol: false, stack: series.stack,
          color: series.color, lineStyle: { width: series.stack ? 0 : 1.5, ...(series.key === 'queued' ? { type: 'dashed' } : {}) },
          areaStyle: series.stack ? { opacity: 0.35 } : undefined,
          data: plotSamples.map(s => [s.timestamp, s.gap ? null : s[series.key]]),
        })) }, { notMerge: true, silent: true });
        } finally { applyingOptions = false; }
      },
    };
  });
});
