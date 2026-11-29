/* Capítulos de una pantalla (ui.pantalla): un capítulo a la vista en lugar de una página larga.

   El servidor entrega todas las secciones de la pantalla (cada una con data-capitulo; las que comparten capítulo llevan el
   mismo) y un índice lateral de enlaces a #capítulo. En Contexto, EDA y Conclusiones el índice va dentro de la pantalla; en
   Modelos cuelga de la vista abierta, en el índice de la sección (.modelos). Este guion solo decide cuál capítulo se ve:
   marca sus secciones con data-activo, la pantalla con data-cap-listo y el enlace con aria-current; el CSS hace el resto.
   La dirección manda: /eda#la-trampa abre ese capítulo, y un enlace a un id que está dentro de otro capítulo lo abre y
   baja hasta él. «Ver todo» (#todo) muestra la página completa. En el último capítulo, «Siguiente» lleva a la pantalla
   que sigue en el recorrido (la tarjeta #siguiente que pone app.py). Las flechas izquierda y derecha pasan de capítulo
   cuando el foco no está en un control. Sin JavaScript se ve el primer capítulo. */
(function () {
  'use strict';
  var CLASE = 'pantalla--capitulos';

  function pantallas() { return Array.prototype.slice.call(document.querySelectorAll('.' + CLASE)); }
  function raiz(p) { return p.closest('.modelos') || p; }
  function secciones(p) {
    return Array.prototype.filter.call(p.children, function (h) { return h.tagName === 'SECTION' && h.hasAttribute('data-capitulo'); });
  }
  function enlaces(p) { return Array.prototype.slice.call(raiz(p).querySelectorAll('.capitulos__enlace')); }
  function claves(p) { return enlaces(p).map(function (a) { return a.getAttribute('data-capitulo'); }); }
  function clave() { try { return decodeURIComponent((window.location.hash || '').slice(1)); } catch (e) { return ''; } }
  /* Al cambiar de página, Dash (React) reutiliza los elementos de la pantalla anterior, con las marcas que dejó este guion.
     Por eso «lista» no es una marca cualquiera sino la firma de los capítulos de la pantalla: si cambian, se inicia de nuevo. */
  function firma(p) { return claves(p).join(',') || '-'; }
  function lista(p) { return p.getAttribute('data-cap-listo') === firma(p); }
  function siguientePantalla() { return document.querySelector('#siguiente a'); }

  /* Índice del capítulo que nombra una clave: su propio identificador o el id de un elemento que está dentro de él */
  function indiceDe(p, c) {
    if (!c) { return -1; }
    var cs = claves(p), i = cs.indexOf(c);
    if (i >= 0) { return i; }
    var el = document.getElementById(c);
    if (!el || !p.contains(el)) { return -1; }
    var s = el.closest('section[data-capitulo]');
    return s ? cs.indexOf(s.getAttribute('data-capitulo')) : -1;
  }

  /* El enlace del capítulo abierto queda a la vista dentro del índice, si el índice tiene su propio desplazamiento */
  function centrar(a) {
    var caja = a.closest('.lateral__pegado');
    if (!caja || caja.scrollHeight <= caja.clientHeight) { return; }
    var r = a.getBoundingClientRect(), c = caja.getBoundingClientRect();
    if (r.top < c.top || r.bottom > c.bottom) { caja.scrollTop += r.top - c.top - (c.height - r.height) / 2; }
  }

  /* Abre lo plegado (ui.detalle, ui.plegar) que contiene a un elemento, o que es ese elemento */
  function abrirHasta(el) {
    if (!el) { return; }
    var propio = el.matches && el.matches('.seccion--plegada') ? el.querySelector('details') : null;
    if (propio) { propio.open = true; }
    for (var n = el; n && n !== document.body; n = n.parentElement) { if (n.tagName === 'DETAILS') { n.open = true; } }
  }

  /* Los gráficos de un capítulo que estaba oculto se dibujaron sin ancho: al mostrarlo se les avisa que se ajusten */
  function redibujar() {
    var avisar = function () { window.dispatchEvent(new Event('resize')); };
    window.requestAnimationFrame(avisar);
    window.setTimeout(avisar, 160);
  }

  /* Lleva la vista al comienzo del capítulo abierto, justo debajo de la barra superior */
  function alInicio(p) {
    var s = secciones(p).filter(function (x) { return x.hasAttribute('data-activo'); })[0];
    if (!s) { return; }
    var superior = document.querySelector('.barra');
    /* Con la cabecera reducida a una línea (la ceja de la lámina), la ceja también queda a la vista */
    var arriba = p.querySelector('.pantalla__arriba');
    var desde = (arriba && arriba.offsetHeight > 0 && arriba.offsetHeight < 96) ? arriba : s;
    var y = desde.getBoundingClientRect().top + window.scrollY - (superior ? superior.offsetHeight : 0) - 24;
    window.scrollTo(0, Math.max(0, y));
  }

  function avisar(p) {
    try { document.dispatchEvent(new CustomEvent('fuga:capitulo', { detail: { capitulo: p.getAttribute('data-cap-todo') ? 'todo' : claves(p)[parseInt(p.getAttribute('data-cap-indice') || '0', 10)] } })); } catch (e) { /* navegador sin CustomEvent */ }
  }

  /* El pie: la cuenta y los botones «Anterior» y «Siguiente». En el último capítulo, «Siguiente» es la pantalla que sigue */
  function pie(p, as, i) {
    var cuenta = p.querySelector('.capitulos__cuenta');
    if (cuenta) { cuenta.textContent = (i + 1) + ' de ' + as.length; }
    [['.capitulos__paso--anterior', i - 1], ['.capitulos__paso--siguiente', i + 1]].forEach(function (par) {
      var a = p.querySelector(par[0]);
      if (!a) { return; }
      var destino = as[par[1]];
      var rotulo = a.querySelector('.capitulos__paso-destino');
      a.removeAttribute('data-pantalla');
      if (destino) {
        a.setAttribute('href', '#' + destino.getAttribute('data-capitulo'));
        a.removeAttribute('aria-disabled');
        if (rotulo) { rotulo.textContent = destino.getAttribute('data-corto') || ''; }
        return;
      }
      var otra = par[1] >= as.length ? siguientePantalla() : null;
      if (otra) {
        var nombre = (otra.querySelector('h3') || otra).textContent.replace(/^\s*Siguiente:\s*/, '');
        a.setAttribute('href', otra.getAttribute('href') || '#');
        a.setAttribute('data-pantalla', '1');
        a.removeAttribute('aria-disabled');
        if (rotulo) { rotulo.textContent = nombre; }
      } else {
        a.setAttribute('href', '#');
        a.setAttribute('aria-disabled', 'true');
        if (rotulo) { rotulo.textContent = ''; }
      }
    });
  }

  function rotuloIndice(p, texto) {
    var actual = raiz(p).querySelector('.lateral__actual');
    if (actual && actual.textContent !== texto) { actual.textContent = texto; }
  }

  function activar(p, i, desplazar) {
    var as = enlaces(p);
    if (!as.length) { return; }
    i = Math.max(0, Math.min(as.length - 1, i));
    var slug = as[i].getAttribute('data-capitulo');
    secciones(p).forEach(function (s) {
      if (s.getAttribute('data-capitulo') === slug) { s.setAttribute('data-activo', '1'); } else { s.removeAttribute('data-activo'); }
    });
    p.removeAttribute('data-cap-todo');
    p.setAttribute('data-cap-listo', firma(p));
    p.setAttribute('data-cap-indice', String(i));
    as.forEach(function (a, k) {
      if (k === i) { a.setAttribute('aria-current', 'true'); centrar(a); } else { a.removeAttribute('aria-current'); }
    });
    var todo = p.querySelector('.capitulos__todo');
    if (todo) { todo.removeAttribute('aria-current'); }
    rotuloIndice(p, as[i].getAttribute('data-corto') || '');
    pie(p, as, i);
    redibujar();
    if (desplazar) { alInicio(p); }
    avisar(p);
  }

  function verTodo(p) {
    p.setAttribute('data-cap-listo', firma(p));
    p.setAttribute('data-cap-todo', '1');
    secciones(p).forEach(function (s) { s.removeAttribute('data-activo'); });
    enlaces(p).forEach(function (a) { a.removeAttribute('aria-current'); });
    var todo = p.querySelector('.capitulos__todo');
    if (todo) { todo.setAttribute('aria-current', 'true'); }
    rotuloIndice(p, 'Todo');
    redibujar();
    avisar(p);
  }

  function escribir(c) {
    try { window.history.replaceState(window.history.state, '', window.location.pathname + window.location.search + (c ? '#' + c : '')); } catch (e) { /* sin historial */ }
  }

  /* Pone la pantalla como dice la dirección. `desplazar`: llevar la vista al comienzo del capítulo (no al abrir sin #) */
  function desdeDireccion(p, desplazar) {
    var c = clave();
    if (c === 'todo') { verTodo(p); return; }
    var i = indiceDe(p, c);
    if (i < 0) {
      if (!lista(p)) { activar(p, 0, false); }
      return;
    }
    activar(p, i, false);
    var el = document.getElementById(c);
    abrirHasta(el);
    if (el && p.contains(el) && claves(p).indexOf(c) < 0) {
      window.requestAnimationFrame(function () { el.scrollIntoView({ block: 'start' }); });
    } else if (desplazar) {
      window.requestAnimationFrame(function () { alInicio(p); });
    }
  }

  function ir(p, slug) {
    var i = indiceDe(p, slug);
    if (i < 0) { return false; }
    escribir(claves(p)[i]);
    activar(p, i, true);
    return true;
  }

  function mover(delta) {
    var p = pantallas()[0];
    if (!p || p.hasAttribute('data-cap-todo')) { return false; }
    var cs = claves(p), i = parseInt(p.getAttribute('data-cap-indice') || '0', 10) + delta;
    if (i < 0 || i >= cs.length) { return false; }
    return ir(p, cs[i]);
  }

  function cerrarIndices() {
    Array.prototype.forEach.call(document.querySelectorAll('.lateral[data-abierto]'), function (n) {
      n.removeAttribute('data-abierto');
      var b = n.querySelector('.lateral__boton');
      if (b) { b.setAttribute('aria-expanded', 'false'); }
    });
  }

  document.addEventListener('click', function (e) {
    var t = e.target && e.target.closest ? e.target : null;
    if (!t) { return; }
    /* El botón «Índice» de las pantallas angostas abre y cierra la lista */
    var boton = t.closest('.lateral__boton');
    if (boton) {
      var nav = boton.closest('.lateral'), abierto = !nav.hasAttribute('data-abierto');
      nav.toggleAttribute('data-abierto', abierto);
      boton.setAttribute('aria-expanded', abierto ? 'true' : 'false');
      return;
    }
    var a = t.closest('a');
    if (!a) { return; }
    if (a.closest('.lateral')) { window.setTimeout(cerrarIndices, 0); }
    var zona = a.closest('.modelos');
    var p = a.closest('.' + CLASE) || (zona ? zona.querySelector('.' + CLASE) : null);
    if (!p) { return; }
    if (a.classList.contains('capitulos__enlace') || a.classList.contains('capitulos__paso')) {
      e.preventDefault();
      if (a.getAttribute('aria-disabled') === 'true') { return; }
      if (a.hasAttribute('data-pantalla')) {                    /* último capítulo: la pantalla que sigue en el recorrido */
        var otra = siguientePantalla();
        if (otra) { otra.click(); }
        return;
      }
      ir(p, (a.getAttribute('href') || '').replace(/^#/, ''));
    } else if (a.classList.contains('capitulos__todo')) {
      e.preventDefault();
      escribir('todo');
      verTodo(p);
    }
  });

  /* Solo las pantallas ya iniciadas: una que está por ser reemplazada (o recién llegada) la atiende «revisar».
     En una pantalla sin capítulos, un enlace a algo plegado lo abre y baja hasta él. */
  function alCambiarDireccion() {
    pantallas().forEach(function (p) { if (lista(p)) { desdeDireccion(p, true); } });
    if (!pantallas().length) {
      var el = document.getElementById(clave());
      if (el) { abrirHasta(el); window.requestAnimationFrame(function () { el.scrollIntoView({ block: 'start' }); }); }
    }
  }
  /* Al abrir algo plegado, sus gráficos se ajustan al ancho que ahora tienen */
  document.addEventListener('toggle', function (e) { if (e.target && e.target.tagName === 'DETAILS' && e.target.open) { redibujar(); } }, true);
  window.addEventListener('hashchange', alCambiarDireccion);
  /* Un enlace de Dash (dcc.Link) a otro capítulo de la misma página cambia la dirección sin «hashchange»: avisa con este
     evento. Si el enlace lleva a otra página, la pantalla nueva se inicia sola cuando aparece (revisar). */
  window.addEventListener('_dashprivate_pushstate', function () { window.setTimeout(alCambiarDireccion, 0); });
  window.addEventListener('popstate', function () { window.setTimeout(alCambiarDireccion, 0); });

  document.addEventListener('keydown', function (e) {
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) { return; }
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') { return; }
    var t = e.target;
    if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) ||
              (t.closest && t.closest('[role="slider"], [role="listbox"], [role="combobox"], [role="radiogroup"], .dash-slider, .dash-dropdown, .dash-table-container')))) { return; }
    if (mover(e.key === 'ArrowRight' ? 1 : -1)) { e.preventDefault(); }
  });

  /* Dash arma la pantalla después de cargar la página y cada vez que se navega: al aparecer una pantalla nueva, se inicia.
     La tarjeta «Siguiente» llega después por su propio callback: cuando llega, el pie del último capítulo la toma. */
  var pendiente = false, destinoVisto = null;
  function revisar() {
    pendiente = false;
    var ps = pantallas();
    document.documentElement.toggleAttribute('data-cap', ps.length > 0);
    ps.forEach(function (p) { if (!lista(p)) { desdeDireccion(p, !!clave()); } });
    var otra = siguientePantalla(), destino = otra ? otra.getAttribute('href') : '';
    if (destino !== destinoVisto) {
      destinoVisto = destino;
      ps.forEach(function (p) {
        if (lista(p) && !p.hasAttribute('data-cap-todo')) { pie(p, enlaces(p), parseInt(p.getAttribute('data-cap-indice') || '0', 10)); }
      });
    }
  }
  new MutationObserver(function () {
    if (!pendiente) { pendiente = true; window.requestAnimationFrame(revisar); }
  }).observe(document.documentElement, { childList: true, subtree: true });

  window.fugaCapitulos = { ir: function (slug) { var p = pantallas()[0]; return p ? ir(p, slug) : false; }, mover: mover };
})();
