/* Shared Galaxy Starfield & Shooting Stars Generator (PopIntel / and /chat) */
(function initGalaxyLayers() {
  const prefersReduced =
    typeof window !== 'undefined' &&
    window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function populate() {
    const layers = document.querySelectorAll('.galaxy-layer');
    if (!layers.length) return;

    layers.forEach((layer) => {
      if (layer.dataset.galaxyReady === 'true') return;
      layer.dataset.galaxyReady = 'true';

      const starCount = parseInt(layer.dataset.starCount || '42', 10);
      const frag = document.createDocumentFragment();

      for (let i = 0; i < starCount; i++) {
        const star = document.createElement('span');
        star.className = 'galaxy-star';
        const size = (Math.random() * 1.8 + 0.8).toFixed(2);
        star.style.width = `${size}px`;
        star.style.height = `${size}px`;
        star.style.left = `${(Math.random() * 100).toFixed(2)}%`;
        star.style.top = `${(Math.random() * 100).toFixed(2)}%`;
        star.style.setProperty('--twinkle-duration', `${(Math.random() * 3.5 + 2.5).toFixed(2)}s`);
        star.style.setProperty('--twinkle-delay', `${(Math.random() * 4).toFixed(2)}s`);
        frag.appendChild(star);
      }

      if (!prefersReduced) {
        const shootingStarCount = parseInt(layer.dataset.meteorCount || '4', 10);
        for (let j = 0; j < shootingStarCount; j++) {
          const meteor = document.createElement('span');
          meteor.className = 'shooting-star';
          meteor.style.left = `${(35 + Math.random() * 65).toFixed(2)}%`;
          meteor.style.top = `${(Math.random() * 45).toFixed(2)}%`;
          meteor.style.setProperty('--trail-length', `${Math.round(95 + Math.random() * 65)}px`);
          meteor.style.setProperty('--shoot-duration', `${(5 + Math.random() * 4).toFixed(2)}s`);
          meteor.style.setProperty(
            '--shoot-delay',
            `${(j * 1.9 + Math.random() * 1.5).toFixed(2)}s`
          );
          frag.appendChild(meteor);
        }
      }

      layer.appendChild(frag);
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', populate);
  } else {
    populate();
  }
})();
