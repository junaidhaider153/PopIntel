/* PopIntel Landing Page Interactivity: Live API Hydration, Leslie Simulator, Search Routing, Motion */
(function initLandingPage() {
  function fmtPop(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return '—';
    const val = Number(n);
    const abs = Math.abs(val);
    if (abs >= 1e9) return `${(val / 1e9).toFixed(2)}B`;
    if (abs >= 1e6) return `${(val / 1e6).toFixed(2)}M`;
    if (abs >= 1e3) return `${(val / 1e3).toFixed(1)}K`;
    return val.toLocaleString();
  }

  function wireSearchToChat(formId, inputId) {
    const form = document.getElementById(formId);
    const input = document.getElementById(inputId);
    if (!form || !input) return;
    form.addEventListener('submit', (e) => {
      e.preventDefault();
      const q = input.value.trim();
      if (!q) {
        window.location.href = '/chat';
        return;
      }
      window.location.href = `/chat?q=${encodeURIComponent(q)}`;
    });
  }

  function initScrollReveal() {
    const els = document.querySelectorAll('.reveal');
    if (!els.length) return;
    if (
      !('IntersectionObserver' in window) ||
      window.matchMedia('(prefers-reduced-motion: reduce)').matches
    ) {
      els.forEach((el) => el.classList.add('is-visible'));
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add('is-visible');
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12, rootMargin: '0px 0px -40px 0px' }
    );
    els.forEach((el) => observer.observe(el));
  }

  function initFaqAccordions() {
    document.querySelectorAll('.faq-toggle').forEach((btn) => {
      btn.addEventListener('click', () => {
        const body = btn.nextElementSibling;
        if (!body) return;
        const isOpen = body.classList.contains('is-open');
        body.classList.toggle('is-open', !isOpen);
        btn.setAttribute('aria-expanded', String(!isOpen));
      });
    });
  }

  async function hydrateLiveHealthAndProfile() {
    try {
      const [healthResp, profResp] = await Promise.all([
        fetch('/health'),
        fetch('/v1/countries/PAK?year=2023'),
      ]);

      let countriesCount = 237;
      let schemaVer = '1.3';
      if (healthResp.ok) {
        const h = await healthResp.json();
        if (h.countries_count) countriesCount = h.countries_count;
        if (h.schema_version) schemaVer = h.schema_version;
        const badge = document.getElementById('hero-badge-text');
        if (badge) {
          badge.textContent = `UN WPP 2024 + World Bank WDI • ${countriesCount} Locations • Embedded DuckDB`;
        }
      }

      if (profResp.ok) {
        const env = await profResp.json();
        const d = env.data || {};
        const popStr = fmtPop(d.total_population);
        const tfrStr = d.tfr != null ? Number(d.tfr).toFixed(2) : '—';
        const medStr = d.median_age != null ? `${Number(d.median_age).toFixed(1)} yr` : '—';
        const workPct = d.age_15_64_pct != null ? Number(d.age_15_64_pct) : null;

        const toastPrimary = document.getElementById('toast-primary');
        const toastSecondary = document.getElementById('toast-secondary');
        if (toastPrimary) {
          toastPrimary.textContent = `${d.country_name || 'Pakistan'} (${d.iso3 || 'PAK'}) • ${popStr} population (${d.year || 2023} est.)`;
        }
        if (toastSecondary) {
          toastSecondary.textContent = `TFR ${tfrStr} • ${countriesCount} locations live • Schema ${schemaVer}`;
        }

        const setTxt = (id, txt) => {
          const el = document.getElementById(id);
          if (el) el.textContent = txt;
        };
        setTxt('interstitial-country', `${d.country_name || 'Pakistan'} (${d.iso3 || 'PAK'})`);
        const interMetrics = document.getElementById('interstitial-metrics');
        if (interMetrics) {
          interMetrics.innerHTML = `<span class="font-semibold text-emerald-400">${popStr}</span> • TFR ${tfrStr} • Median Age ${medStr}`;
        }
        setTxt('feature-card-country', `${d.country_name || 'Pakistan'} (${d.iso3 || 'PAK'})`);
        setTxt('feature-card-pop', popStr);
        setTxt('feature-card-tfr', tfrStr);
        setTxt('feature-card-med', medStr);
        setTxt('pipeline-country', `${d.country_name || 'Pakistan'} (${d.iso3 || 'PAK'})`);
        setTxt('pipeline-pop', popStr);
        setTxt('pipeline-tfr', tfrStr);
        setTxt('pipeline-med', medStr);
        if (workPct !== null) {
          setTxt('pipeline-working-share', `${workPct.toFixed(1)}%`);
          const bar = document.getElementById('pipeline-working-bar');
          if (bar) bar.style.width = `${Math.min(100, Math.max(5, workPct)).toFixed(1)}%`;
        }
      }
    } catch (_err) {
      // Static fallback numbers stay visible gracefully if API is not ready
    }
  }

  function bucketAgeBand(ageGroup) {
    if (!ageGroup) return '65+';
    if (ageGroup.includes('+')) return '65+';
    const lo = parseInt(String(ageGroup).split('-')[0], 10);
    if (Number.isNaN(lo)) return '65+';
    if (lo <= 14) return '0-14';
    if (lo <= 39) return '15-39';
    if (lo <= 64) return '40-64';
    return '65+';
  }

  function initLiveLeslieSimulator() {
    const slider = document.getElementById('tfr-slider');
    const tfrValEl = document.getElementById('tfr-value');
    const countrySelect = document.getElementById('sim-country-select');
    const subtitleEl = document.getElementById('sim-subtitle');
    const popTargetEl = document.getElementById('sim-pop-target');
    const pctChangeEl = document.getElementById('sim-pct-change');
    const momShareEl = document.getElementById('sim-momentum-share');

    const bars = {
      '0-14': {
        male: document.getElementById('pyramid-bar-male-0-14'),
        female: document.getElementById('pyramid-bar-female-0-14'),
      },
      '15-39': {
        male: document.getElementById('pyramid-bar-male-15-39'),
        female: document.getElementById('pyramid-bar-female-15-39'),
      },
      '40-64': {
        male: document.getElementById('pyramid-bar-male-40-64'),
        female: document.getElementById('pyramid-bar-female-40-64'),
      },
      '65+': {
        male: document.getElementById('pyramid-bar-male-65-plus'),
        female: document.getElementById('pyramid-bar-female-65-plus'),
      },
    };

    if (!slider || !tfrValEl || !countrySelect) return;

    let debounceTimer = null;
    let activeController = null;

    async function runSimulation() {
      const iso3 = countrySelect.value || 'PAK';
      const targetTfr = parseFloat(slider.value);
      tfrValEl.textContent = targetTfr.toFixed(2);

      if (activeController) {
        activeController.abort();
      }
      activeController = new AbortController();

      try {
        const resp = await fetch('/v1/simulate/cohort', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: activeController.signal,
          body: JSON.stringify({
            iso3,
            origin_year: 2023,
            horizon_years: 30,
            tfr_target: targetTfr,
            tfr_convergence_years: 15,
            include_momentum_decomposition: true,
          }),
        });
        if (!resp.ok) return;
        const env = await resp.json();
        const data = env.data || {};
        const snaps = Array.isArray(data.pyramid_snapshots) ? data.pyramid_snapshots : [];
        const finalSnap = snaps.length ? snaps[snaps.length - 1] : null;

        if (subtitleEl) {
          subtitleEl.textContent = `${data.country_name || iso3} (${data.iso3 || iso3}) • ${data.target_year || 2053} Simulated (+${data.horizon_years || 30}y from ${data.origin_year || 2023})`;
        }
        if (popTargetEl) popTargetEl.textContent = fmtPop(data.pop_target);
        if (pctChangeEl && data.total_pct_change != null) {
          const pct = Number(data.total_pct_change);
          pctChangeEl.textContent = `${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%`;
        }
        if (momShareEl) {
          const mom = data.momentum_decomposition;
          if (mom && mom.momentum_share_pct != null) {
            momShareEl.textContent = `${Number(mom.momentum_share_pct).toFixed(1)}%`;
          } else {
            momShareEl.textContent = '—';
          }
        }

        if (finalSnap && Array.isArray(finalSnap.buckets)) {
          const totals = {
            '0-14': { male: 0, female: 0 },
            '15-39': { male: 0, female: 0 },
            '40-64': { male: 0, female: 0 },
            '65+': { male: 0, female: 0 },
          };
          finalSnap.buckets.forEach((b) => {
            const band = bucketAgeBand(b.age_group);
            totals[band].male += Number(b.male || 0);
            totals[band].female += Number(b.female || 0);
          });

          const maxVal = Math.max(
            1,
            ...Object.values(totals).flatMap((v) => [v.male, v.female])
          );
          Object.entries(totals).forEach(([band, pair]) => {
            const mPct = Math.max(6, Math.min(98, (pair.male / maxVal) * 95));
            const fPct = Math.max(6, Math.min(98, (pair.female / maxVal) * 95));
            if (bars[band].male) bars[band].male.style.width = `${mPct.toFixed(1)}%`;
            if (bars[band].female) bars[band].female.style.width = `${fPct.toFixed(1)}%`;
          });
        }
      } catch (err) {
        if (err && err.name === 'AbortError') return;
      }
    }

    function scheduleSim() {
      tfrValEl.textContent = parseFloat(slider.value).toFixed(2);
      if (debounceTimer) clearTimeout(debounceTimer);
      debounceTimer = setTimeout(runSimulation, 140);
    }

    slider.addEventListener('input', scheduleSim);
    countrySelect.addEventListener('change', () => {
      const defaults = { PAK: 2.5, IND: 1.9, JPN: 1.4, NGA: 3.2, BRA: 1.6, USA: 1.7 };
      const nextVal = defaults[countrySelect.value] || 2.1;
      slider.value = nextVal.toFixed(2);
      scheduleSim();
    });

    // Initial live hydration
    runSimulation();
  }

  document.addEventListener('DOMContentLoaded', () => {
    wireSearchToChat('hero-search-form', 'hero-search-input');
    wireSearchToChat('closing-cta-form', 'closing-cta-input');
    initScrollReveal();
    initFaqAccordions();
    hydrateLiveHealthAndProfile();
    initLiveLeslieSimulator();
  });
})();
