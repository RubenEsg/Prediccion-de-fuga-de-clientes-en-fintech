"""Pruebas de la app: cada sección y vista responde, sus callbacks corren con los valores iniciales y las cifras son las
de los datos. Corren probar_app.py, verificar_cifras.py y la parte estática de verificar_estilo.py (el sistema de diseño:
colores, tipografía y componentes), que no necesitan navegador."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from conftest import RAIZ


def _correr(guion: str) -> subprocess.CompletedProcess:
    entorno = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    entorno.pop("FUGA_SOLO", None)
    return subprocess.run([sys.executable, "-B", str(RAIZ / guion)], cwd=RAIZ, env=entorno, capture_output=True, text=True,
                          encoding="utf-8", timeout=900)


def test_rutas_y_redirecciones():
    import app
    c = app.server.test_client()
    for ruta in ["/", "/eda", "/conclusiones"] + [app.ruta_vista(v) for v, *_ in app.VISTAS]:
        assert c.get(ruta).status_code == 200, ruta
    r = c.get("/limites")                        # la pantalla Límites de la primera versión: hoy, la sección Conclusiones
    assert r.status_code == 302 and r.headers["Location"].endswith("/conclusiones")
    r = c.get("/cliente?fila=4")
    assert r.status_code == 302 and r.headers["Location"].endswith("/modelos/cliente?fila=4")
    r = c.get("/original")                       # el atajo a la subsección del modelo original
    assert r.status_code == 302 and r.headers["Location"].endswith(app.ruta_vista("original"))
    assert [g for g, _n in app.GRUPOS] == ["todos", "original", "ebm"]
    assert {g for _v, _n, _p, g, *_ in app.VISTAS} == {"todos", "original", "ebm"}
    assert c.get("/documento/no-existe").status_code == 404


@pytest.mark.parametrize("guion", ["probar_app.py", "verificar_cifras.py", "verificar_estilo.py"])
def test_guion_pasa(guion):
    r = _correr(guion)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def _capitulos(ruta: str) -> set[str]:
    """Los capítulos (data-capitulo) de la pantalla de una ruta, armando su layout como lo hace Dash."""
    import dash
    import app  # noqa: F401  (registra las páginas)
    arbol = None
    for pagina in dash.page_registry.values():
        if pagina.get("path_template") and ruta.startswith("/modelos/"):
            arbol = pagina["layout"](vista=ruta.rsplit("/", 1)[1])
        elif pagina.get("path") == ruta and not pagina.get("path_template"):
            arbol = pagina["layout"]() if callable(pagina["layout"]) else pagina["layout"]
        if arbol is not None:
            break
    assert arbol is not None, ruta
    encontrados, cola = set(), [arbol]
    while cola:
        nodo = cola.pop()
        if isinstance(nodo, (list, tuple)):
            cola.extend(nodo)
            continue
        capitulo = getattr(nodo, "data-capitulo", None)
        if capitulo:
            encontrados.add(capitulo)
        hijos = getattr(nodo, "children", None)
        if hijos is not None and not isinstance(hijos, str):
            cola.append(hijos)
    return encontrados


def test_paradas_de_la_sustentacion():
    """Cada parada de la guía de la sustentación lleva a una pantalla que existe y a un capítulo de esa pantalla."""
    import app
    paradas = app.paradas()
    assert [p["i"] for p in paradas] == list(range(len(paradas)))
    assert len(paradas) == sum(len(lista) for *_resto, lista in app.SUSTENTACION)
    assert sum(minutos for _parte, _tema, minutos, _lista in app.SUSTENTACION) == 15       # los 15 minutos de la guía (§11)
    rutas = {"/", "/eda", "/conclusiones"} | {app.ruta_vista(v) for v, *_ in app.VISTAS}
    capitulos: dict[str, set[str]] = {}
    for p in paradas:
        assert p["ruta"] in rutas, p
        if p["ruta"] not in capitulos:
            capitulos[p["ruta"]] = _capitulos(p["ruta"])
        assert not p["capitulo"] or p["capitulo"] in capitulos[p["ruta"]], (p["nombre"], p["ruta"], sorted(capitulos[p["ruta"]]))


def test_capitulos_de_una_pantalla():
    """ui.pantalla arma la barra de capítulos: uno por rótulo corto, y las secciones seguidas con el mismo rótulo, juntas."""
    import ui
    pantalla = ui.pantalla([ui.encabezado("¿Pregunta?", "Respuesta."),
                            ui.seccion("Los datos: una tabla", [], corto="Datos"), ui.seccion("El diccionario", [], corto="Datos"),
                            ui.seccion("Límites y ética: lo que no se puede afirmar", [])])
    secciones = [h for h in pantalla.children if getattr(h, "data-capitulo", None)]
    assert [getattr(s, "data-capitulo") for s in secciones] == ["datos", "datos", "limites-y-etica"]
    assert "pantalla--capitulos" in pantalla.className
    una = ui.pantalla([ui.encabezado("¿Pregunta?"), ui.seccion("Una sola", [])])
    assert "pantalla--capitulos" not in una.className


def test_el_dash_va_en_el_orden_de_la_sustentacion():
    """Las secciones de la barra, el recorrido «Siguiente» y las paradas de la guía avanzan en el mismo orden: Contexto, EDA,
    Modelos (los diez modelos y el modelo original) y Conclusiones, que es la última. El anexo de la EBM queda fuera del
    recorrido, pero sus vistas siguen respondiendo."""
    import app
    assert [s[1] for s in app.SECCIONES] == ["contexto", "eda", "modelos", "conclusiones"]
    orden = {ruta: i for i, ruta in enumerate(app.RECORRIDO)}
    anexo = [app.ruta_vista(v) for v, _n, _p, g, *_ in app.VISTAS if g == "ebm"]
    assert app.ANEXO == anexo and not set(anexo) & set(orden)
    assert sorted(orden) == sorted(({"/", "/eda", "/conclusiones"} | {app.ruta_vista(v) for v, *_ in app.VISTAS}) - set(anexo))
    assert app.RECORRIDO[0] == "/" and app.RECORRIDO[-1] == "/conclusiones"
    assert app.siguiente(anexo[0]) is None and app.siguiente("/conclusiones") is not None
    pasos = [orden[p["ruta"]] for p in app.paradas()]
    assert pasos == sorted(pasos), "una parada de la guía obliga a devolverse a una pantalla anterior"
    assert _capitulos("/") >= {"resumen", "problema", "datos"} and _capitulos("/conclusiones") >= {"conclusiones", "limites-y-etica"}


def test_el_indice_de_modelos_lleva_las_vistas_y_los_capitulos_de_la_abierta():
    """En Modelos hay un solo índice: las vistas por grupo y, colgando de la vista abierta, sus capítulos."""
    import dash
    import app  # noqa: F401
    pagina = next(p for p in dash.page_registry.values() if p.get("path_template"))
    arbol = pagina["layout"](vista="original")

    def buscar(nodo, clase, fuera):
        if isinstance(nodo, (list, tuple)):
            for h in nodo:
                buscar(h, clase, fuera)
        elif nodo is not None and not isinstance(nodo, (str, int, float)):
            if clase in (getattr(nodo, "className", "") or "").split():
                fuera.append(nodo)
            buscar(getattr(nodo, "children", None), clase, fuera)
        return fuera

    assert len(buscar(arbol, "lateral", [])) == 1, "la vista no debe traer un segundo índice"
    assert len(buscar(arbol, "capitulos__enlace", [])) == len(_capitulos(app.ruta_vista("original")))
    activos = buscar(arbol, "lateral__enlace--activo", [])
    assert len(activos) == 1 and activos[0].href == app.ruta_vista("original")


def test_lo_que_no_se_dice_va_plegado():
    """ui.detalle y ui.plegar dejan a la vista solo lo esencial: lo demás sigue en la página, dentro de un bloque plegado."""
    import ui
    from dash import html
    seccion = ui.plegar(ui.seccion("El diccionario: qué entra al modelo", [html.P("cuerpo")], subtitulo="sub", id="dicc"), corto="Datos")
    assert seccion.className == "seccion seccion--plegada" and getattr(seccion, "data-corto") == "Datos" and seccion.id == "dicc"
    plegado = seccion.children[0]
    assert type(plegado).__name__ == "Details" and "plegada" in plegado.className
    pantalla = ui.pantalla([ui.encabezado("¿Pregunta?"), ui.seccion("Los datos: una tabla", [], corto="Datos"), seccion,
                            ui.seccion("La metodología", [])])
    capitulos = [getattr(h, "data-capitulo") for h in pantalla.children if getattr(h, "data-capitulo", None)]
    assert capitulos == ["datos", "datos", "la-metodologia"], "la sección plegada queda en el capítulo de la que acompaña"
    bloque = ui.detalle([html.P("uno"), None], "Más estudios")
    assert type(bloque).__name__ == "Details" and len(bloque.children[1].children) == 1


def test_el_indice_de_modelos_no_lista_el_anexo():
    """El índice de Modelos trae las siete vistas que se exponen o que pide la guía; el anexo solo aparece estando en él."""
    import dash
    import app
    pagina = next(p for p in dash.page_registry.values() if p.get("path_template"))

    def enlaces(vista):
        fuera, cola = [], [pagina["layout"](vista=vista)]
        while cola:
            n = cola.pop()
            if isinstance(n, (list, tuple)):
                cola.extend(n)
            elif n is not None and not isinstance(n, (str, int, float)):
                if "lateral__enlace" in (getattr(n, "className", "") or "").split():
                    fuera.append(n.href)
                cola.append(getattr(n, "children", None))
        return set(fuera)

    assert enlaces("lideres") == {app.ruta_vista(v) for v, _n, _p, g, *_ in app.VISTAS if g != "ebm"}
    assert enlaces("propuesto") == {app.ruta_vista(v) for v, *_ in app.VISTAS}


def test_una_lamina_deja_a_la_vista_lo_de_la_diapositiva():
    """ui.seccion(…, lamina=…) muestra el título y la lámina, y deja el subtítulo, el cuerpo y las fuentes en una sola fila
    plegada. Las piezas de la lámina (cifras, frase, remate, pasos y gráfico de puntos) se arman sin estilos a mano."""
    import ui
    from dash import html
    lamina = [ui.cifras_lamina([ui.dato("12", "clientes.", "Rótulo", foco=True), ui.dato("3", "sin rótulo.")], 2), ui.frase("Una frase."),
              ui.remate("El mensaje.", "Título"), ui.pasos_lamina([("Fase 1", "Uno", "Texto")]),
              ui.escala_puntos([("A", "0,8", 0.2, True), ("B", "0,7", 1.4, False)])]
    s = ui.seccion("Título corto", [html.P("cuerpo")], subtitulo="El título largo de antes", fuentes=["datos/x.csv"], lamina=lamina,
                   corto="Capítulo", resto="Más")
    assert s.className == "seccion seccion--lamina" and getattr(s, "data-corto") == "Capítulo"
    cab, *vista, plegado = s.children
    assert [type(h).__name__ for h in cab.children] == ["H2"], "en la cabecera queda solo el título"
    assert len(vista) == len(lamina) and type(plegado).__name__ == "Details"
    resumen, cuerpo = plegado.children
    assert resumen.children[-1].children == "Más" and len(cuerpo.children) == 3, "subtítulo, cuerpo y fuentes van plegados"
    fichas = vista[0].children
    assert "cifra--foco" in fichas[0].className and "cifra--sin-rotulo" in fichas[1].className
    puntos = vista[-1].children
    assert "escala__fila--foco" in puntos[0].className and puntos[1].children[1].children.style == {"--p": "100.0%"}
    assert ui.seccion("Sin lámina", [html.P("x")], subtitulo="sub").className == "seccion"


def test_los_capitulos_que_se_exponen_son_laminas():
    """Cada parada de la sustentación que abre un capítulo cae en una sección armada como lámina."""
    import dash
    import app

    def arbol(ruta):
        for pagina in dash.page_registry.values():
            if pagina.get("path_template") and ruta.startswith("/modelos/"):
                return pagina["layout"](vista=ruta.rsplit("/", 1)[1])
            if pagina.get("path") == ruta and not pagina.get("path_template"):
                return pagina["layout"]() if callable(pagina["layout"]) else pagina["layout"]
        raise AssertionError(ruta)

    def laminas(nodo, fuera):
        if isinstance(nodo, (list, tuple)):
            for h in nodo:
                laminas(h, fuera)
        elif hasattr(nodo, "children") or hasattr(nodo, "className"):
            if "seccion--lamina" in (getattr(nodo, "className", "") or "").split() and getattr(nodo, "data-capitulo", None):
                fuera.add(getattr(nodo, "data-capitulo"))
            laminas(getattr(nodo, "children", None), fuera)
        return fuera

    por_ruta = {}
    for parada in app.paradas():
        if parada["capitulo"]:
            por_ruta.setdefault(parada["ruta"], set()).add(parada["capitulo"])
    assert por_ruta, "la guía tiene paradas con capítulo"
    for ruta, capitulos in por_ruta.items():
        faltan = capitulos - laminas(arbol(ruta), set())
        assert not faltan, f"{ruta}: capítulos de la guía sin lámina: {sorted(faltan)}"
