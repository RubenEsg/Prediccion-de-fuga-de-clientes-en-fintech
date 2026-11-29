/* Guía de la sustentación (app.guia): una barra flotante con las paradas de la exposición, en orden.

   El servidor entrega la barra oculta, con cada parada como un enlace (guia-parada-<i>) y la lista en data-paradas. Este
   guion la muestra cuando se pulsa «Sustentación» en la barra superior, recuerda en la sesión que está abierta y en qué
   parada va, y pasa de una a otra pulsando el enlace de la parada (el mismo camino que cualquier enlace del dash). Con la
   guía abierta, Av Pág y Re Pág (las teclas de un pasador de diapositivas) van a la parada siguiente y a la anterior. Si
   la sesión no deja guardar nada, la guía funciona igual mientras la página esté abierta. */
(function () {
  'use strict';
  var CLAVE = 'fuga-guia';
  var estado = { abierta: false, indice: -1 };

  function leer() {
    try {
      var crudo = window.sessionStorage.getItem(CLAVE);
      if (crudo) { var v = JSON.parse(crudo); estado.abierta = !!v.abierta; estado.indice = typeof v.indice === 'number' ? v.indice : -1; }
    } catch (e) { /* sin almacenamiento: se empieza de cero */ }
  }
  function guardar() {
    try { window.sessionStorage.setItem(CLAVE, JSON.stringify(estado)); } catch (e) { /* sin almacenamiento */ }
  }

  function raiz() { return document.getElementById('guia'); }
  var lista = null;
  function paradas() {
    if (lista) { return lista; }
    var g = raiz();
    if (!g) { return []; }
    try { lista = JSON.parse(g.getAttribute('data-paradas') || '[]'); } catch (e) { lista = []; }
    return lista;
  }
  function normal(ruta) { return (ruta || '/').replace(/\/+$/, '') || '/'; }
  function capitulo() {
    var a = document.querySelector('.capitulos__enlace[aria-current]');
    return a ? a.getAttribute('data-capitulo') : '';
  }

  /* La parada que corresponde a lo que hay en pantalla (la más cercana a la actual si hay varias), o -1 */
  function enPantalla() {
    var ps = paradas(), ruta = normal(window.location.pathname), cap = capitulo(), mejor = -1;
    for (var i = 0; i < ps.length; i++) {
      if (normal(ps[i].ruta) !== ruta || (ps[i].capitulo && ps[i].capitulo !== cap)) { continue; }
      if (mejor < 0 || Math.abs(i - estado.indice) < Math.abs(mejor - estado.indice)) { mejor = i; }
    }
    return mejor;
  }

  function texto(id, valor) { var el = document.getElementById(id); if (el && el.textContent !== valor) { el.textContent = valor; } }

  function pintar() {
    var g = raiz(), boton = document.getElementById('guia-abrir');
    if (!g) { return; }
    var ps = paradas();
    if (estado.abierta) { g.removeAttribute('hidden'); } else { g.setAttribute('hidden', ''); }
    document.documentElement.toggleAttribute('data-guia', estado.abierta);
    if (boton) { boton.setAttribute('aria-pressed', estado.abierta ? 'true' : 'false'); }
    if (!estado.abierta || !ps.length) { return; }
    var i = Math.max(0, Math.min(ps.length - 1, estado.indice)), p = ps[i];
    texto('guia-parte', p.parte);
    texto('guia-nombre', p.nombre);
    texto('guia-cuenta', (i + 1) + ' de ' + ps.length);
    g.toggleAttribute('data-fuera', enPantalla() !== i);
    var ant = document.getElementById('guia-anterior'), sig = document.getElementById('guia-siguiente');
    if (ant) { ant.disabled = i <= 0; }
    if (sig) { sig.disabled = i >= ps.length - 1; }
    ps.forEach(function (_p, k) {
      var a = document.getElementById('guia-parada-' + k);
      if (a) { if (k === i) { a.setAttribute('aria-current', 'step'); } else { a.removeAttribute('aria-current'); } }
    });
  }

  function panel(abrir) {
    var pn = document.getElementById('guia-panel'), b = document.getElementById('guia-indice');
    if (!pn) { return; }
    var abierto = abrir === undefined ? pn.hasAttribute('hidden') : abrir;
    if (abierto) { pn.removeAttribute('hidden'); } else { pn.setAttribute('hidden', ''); }
    if (b) { b.setAttribute('aria-expanded', abierto ? 'true' : 'false'); }
  }

  /* Una parada sin capítulos (Predicción en vivo) se muestra desde sus controles, no desde el título de la pantalla */
  var porBajar = null;
  function titulo() { var h = document.querySelector('.cabecera__pregunta'); return h ? h.textContent : ''; }
  function bajar() {
    if (!porBajar) { return; }
    var p = paradas()[porBajar.indice];
    if (!p || normal(window.location.pathname) !== normal(p.ruta)) { return; }
    if (porBajar.titulo !== null && titulo() === porBajar.titulo) { return; }            /* la página nueva aún no llegó */
    var destino = document.querySelector('.pantalla:not(.pantalla--capitulos) .encabezado > .controles');
    porBajar = null;
    if (!destino) { return; }
    var barra = document.querySelector('.barra');
    window.scrollTo(0, Math.max(0, destino.getBoundingClientRect().top + window.scrollY - (barra ? barra.offsetHeight : 0) - 12));
  }

  function ir(i) {
    var ps = paradas();
    if (i < 0 || i >= ps.length) { return false; }
    var a = document.getElementById('guia-parada-' + i);
    if (!a) { return false; }
    estado.indice = i;
    guardar();
    panel(false);
    porBajar = ps[i].capitulo ? null : { indice: i, titulo: normal(window.location.pathname) === normal(ps[i].ruta) ? null : titulo() };
    a.click();                       /* el enlace de Dash cambia de página o, en la misma, de capítulo (capitulos.js) */
    pintar();
    window.setTimeout(bajar, 0);
    return true;
  }

  function abrir() {
    estado.abierta = true;
    var aqui = enPantalla();
    if (aqui >= 0) { estado.indice = aqui; guardar(); pintar(); } else { ir(Math.max(0, estado.indice)); }
  }
  function cerrar() { estado.abierta = false; guardar(); panel(false); pintar(); }

  /* Si se navega a mano hasta una parada, la guía se pone en ella */
  function sincronizar() {
    if (!estado.abierta) { return; }
    bajar();
    var aqui = enPantalla();
    if (aqui >= 0 && aqui !== estado.indice) { estado.indice = aqui; guardar(); }
    pintar();
  }

  document.addEventListener('click', function (e) {
    var t = e.target && e.target.closest ? e.target : null;
    if (!t) { return; }
    if (t.closest('#guia-abrir')) { if (estado.abierta) { cerrar(); } else { abrir(); } return; }
    if (t.closest('[data-guia-empezar]')) { e.preventDefault(); estado.abierta = true; ir(0); return; }
    if (t.closest('#guia-cerrar')) { cerrar(); return; }
    if (t.closest('#guia-anterior')) { ir(estado.indice - 1); return; }
    if (t.closest('#guia-siguiente')) { ir(estado.indice + 1); return; }
    if (t.closest('#guia-indice')) { panel(); return; }
    var parada = t.closest('.guia__parada');
    if (parada) {
      var i = parseInt((parada.id || '').replace('guia-parada-', ''), 10);
      if (!isNaN(i)) { estado.indice = i; guardar(); panel(false); window.setTimeout(pintar, 0); }
      return;
    }
    if (!t.closest('#guia')) { panel(false); }
  });

  document.addEventListener('keydown', function (e) {
    if (!estado.abierta || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) { return; }
    if (e.key === 'Escape') { panel(false); return; }
    if (e.key !== 'PageDown' && e.key !== 'PageUp') { return; }
    var t = e.target;
    if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) { return; }
    e.preventDefault();
    ir(estado.indice + (e.key === 'PageDown' ? 1 : -1));
  });

  document.addEventListener('fuga:capitulo', sincronizar);
  window.addEventListener('popstate', function () { window.setTimeout(sincronizar, 60); });

  /* Dash arma la página después de cargar y cada vez que se navega: al cambiar el contenido, se revisa dónde se está */
  var pendiente = false, listo = false;
  new MutationObserver(function () {
    if (pendiente) { return; }
    pendiente = true;
    window.requestAnimationFrame(function () {
      pendiente = false;
      if (!raiz()) { return; }
      if (!listo) { listo = true; leer(); pintar(); }
      sincronizar();
    });
  }).observe(document.documentElement, { childList: true, subtree: true });
})();
