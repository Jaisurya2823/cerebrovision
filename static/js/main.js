import { initHeroScene } from './scene.js';

// ---------- Lenis smooth scroll, driven by GSAP's ticker ----------
const lenis = new Lenis({ duration: 1.1, smoothWheel: true });
gsap.ticker.add((time) => lenis.raf(time * 1000));
gsap.ticker.lagSmoothing(0);

gsap.registerPlugin(ScrollTrigger);
lenis.on('scroll', ScrollTrigger.update);

// ---------- Hero three.js scene ----------
const heroCanvas = document.getElementById('hero-canvas');
initHeroScene(heroCanvas);

// ---------- One orchestrated hero entrance (the page's single bold motion moment) ----------
const heroTimeline = gsap.timeline({ defaults: { ease: 'power3.out' } });
heroTimeline
  .from('nav', { y: -24, opacity: 0, duration: 0.6 })
  .from('.hero-copy h1', { y: 28, opacity: 0, duration: 0.8 }, '-=0.25')
  .from('.hero-copy p', { y: 18, opacity: 0, duration: 0.7 }, '-=0.45')
  .from('.hero-stat', { y: 14, opacity: 0, duration: 0.6, stagger: 0.12 }, '-=0.4')
  .from('#hero-canvas', { opacity: 0, scale: 0.92, duration: 1 }, '-=0.6');

// ---------- Process steps: reveal once, as they enter view ----------
gsap.utils.toArray('.step').forEach((step, i) => {
  ScrollTrigger.create({
    trigger: step,
    start: 'top 85%',
    once: true,
    onEnter: () => gsap.fromTo(
      step,
      { opacity: 0, y: 18 },
      { opacity: 1, y: 0, duration: 0.7, delay: i * 0.08, ease: 'power2.out' }
    ),
  });
});

// ---------- Upload dropzone UI ----------
const fileInput = document.getElementById('bt_image');
const dropzone = document.getElementById('dropzone');
const dropzoneLabel = dropzone ? dropzone.querySelector('.dropzone-label') : null;
const defaultLabel = dropzoneLabel ? dropzoneLabel.textContent : '';

if (fileInput && dropzone && dropzoneLabel) {
  fileInput.addEventListener('change', () => {
    if (fileInput.files && fileInput.files[0]) {
      dropzoneLabel.textContent = fileInput.files[0].name;
    } else {
      dropzoneLabel.textContent = defaultLabel;
    }
  });

  ['dragenter', 'dragover'].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.add('is-dragover'); })
  );
  ['dragleave', 'drop'].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.remove('is-dragover'); })
  );
  dropzone.addEventListener('drop', (e) => {
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      fileInput.files = e.dataTransfer.files;
      dropzoneLabel.textContent = e.dataTransfer.files[0].name;
    }
  });
}

// ---------- Result page reveal (safe no-op on index.html, where these don't exist) ----------
if (document.querySelector('.result-panel')) {
  gsap.from('.result-panel', { y: 24, opacity: 0, duration: 0.8, ease: 'power3.out' });
}
