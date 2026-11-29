"""Sección Modelos (/modelos/<vista>): una sola página con las vistas de app.VISTAS en tres grupos (app.GRUPOS).

«Los diez modelos» reúne lo que la guía pide para todos (tabla de líderes, predicción en vivo con selector de modelo,
diagnóstico, interpretabilidad global y comparación estadística); «El modelo original: BDL» reúne la subsección del
modelo original (descripción, pseudocódigo, diferencias con la literatura, convergencia, pruebas, robustez y veredicto) y
su ficha; «La EBM, benchmark interpretable» conserva las vistas de la EBM del Entregable 3 (su algoritmo, cómo decide, un
cliente, la campaña, su robustez y sus errores), con un aviso arriba que dice que es un benchmark y no el modelo original.
El índice lateral lista las vistas por grupo, en el orden de la sustentación, y cuelga de la vista abierta sus capítulos;
cada vista es un módulo de secciones/ y la página lo arma con los parámetros de la dirección (?tarea=, ?fila=, ?modelo=…). Todos los módulos se importan al cargar este archivo, para que sus callbacks
queden registrados antes de que arranque el servidor.
"""
import importlib

import dash
from dash import dcc, html

import app
import ui

MODULOS = {v: importlib.import_module(f"secciones.{modulo}") for v, _n, _p, _g, modulo, _i in app.VISTAS
           if not app.SOLO or v in app.SOLO}
NOMBRE = {v: n for v, n, *_ in app.VISTAS}
GRUPO = {v: g for v, _n, _p, g, *_ in app.VISTAS}


def _titulo(vista=None, **_):
    return f"{NOMBRE.get(vista, 'Modelos')} · Modelos · {app.MARCA}"


def _descripcion(vista=None, **_):
    pregunta = next((p for v, _n, p, *_ in app.VISTAS if v == vista), app.SECCIONES[2][3])
    return f"{pregunta} {app.DESCRIPCION}"


dash.register_page(__name__, path=app.ruta_vista(app.VISTA_INICIAL), path_template="/modelos/<vista>", name="Modelos",
                   title=_titulo, description=_descripcion)


def _clases(nodo):
    return (getattr(nodo, "className", "") or "").split()


def _sacar_indice(pantalla):
    """Saca de la pantalla de una vista el índice de capítulos que le puso ui.pantalla y devuelve (lista de capítulos,
    controles); (None, None) si la vista no tiene capítulos. En Modelos esos capítulos cuelgan de la vista en el índice
    de la sección, en lugar de ir en un índice propio."""
    hijos = getattr(pantalla, "children", None)
    if not isinstance(hijos, list):
        return None, None
    for k, h in enumerate(hijos):
        if {"lateral", "capitulos"} <= set(_clases(h)):
            del hijos[k]
            pantalla.className = " ".join(c for c in _clases(pantalla) if c != "pantalla--indice")
            partes = list(h.children.children)                                # los hijos de .lateral__pegado
            controles = next((p for p in partes if "controles" in _clases(p)), None)
            dentro = next(p for p in partes if "lateral__dentro" in _clases(p))
            return next(p for p in dentro.children if "capitulos__lista" in _clases(p)), controles
    return None, None


def indice(vista, capitulos=None, controles=None):
    """El índice lateral de Modelos: las vistas en sus grupos, en el orden de la sustentación; la actual, en negrita y
    con sus capítulos debajo. El anexo de la EBM solo aparece cuando se está en una de sus vistas."""
    grupo_actual = GRUPO.get(vista, app.GRUPOS[0][0])
    cuerpo = []
    for grupo, rotulo in app.GRUPOS:
        vistas = [(v, n, p) for v, n, p, g, *_ in app.VISTAS if g == grupo]
        if grupo == "ebm" and grupo_actual != "ebm":
            continue                          # el anexo no se lista: se llega a él desde Conclusiones › Equipo
        enlaces = []
        for v, n, p in vistas:
            activa = v == vista
            hijos = [n] + ([html.Span(" (vista actual)", className="oculto")] if activa else [])
            enlace = dcc.Link(hijos, href=app.ruta_vista(v), title=p,
                              className="lateral__enlace" + (" lateral__enlace--activo" if activa else ""))
            enlaces.append(html.Li([enlace, capitulos] if activa and capitulos is not None else enlace))
        cuerpo += [html.P(rotulo, className="lateral__grupo"), html.Ul(enlaces, className="lateral__lista")]
    return ui.lateral(cuerpo, controles, "Vistas de Modelos", clase="lateral--arbol")


def aviso_benchmark():
    """El aviso que encabeza las vistas del grupo de la EBM: es un benchmark, y el modelo original es otro."""
    return ui.aviso(html.Div([
        html.P("La EBM viene de la librería interpret: fue el «modelo nuevo» del Entregable 3 y, tras la corrección del proyecto, "
               "queda como benchmark reciente e interpretable. Estas vistas conservan su análisis de entonces, frente a los siete "
               "modelos de clase. El modelo original del proyecto es BDL, programado desde cero."),
        html.Div(ui.boton("Ver el modelo original", href=app.ruta_vista("original"), icono="modelo", pequeno=True), className="botonera"),
    ]), None, "La EBM es un benchmark, no el modelo original")


def layout(vista=None, **consulta):
    if vista not in MODULOS:
        return html.Div([indice(None), ui.pantalla([
            ui.encabezado("Esa vista no existe", "Elija una de las vistas de Modelos del índice.", pantalla="inicio")])],
            className="modelos")
    pantalla = MODULOS[vista].layout(**consulta)
    if GRUPO.get(vista) == "ebm" and isinstance(getattr(pantalla, "children", None), list):
        pantalla.children.insert(1, aviso_benchmark())          # bajo la cabecera de la vista, con el espacio de una sección
    capitulos, controles = _sacar_indice(pantalla)
    return html.Div([indice(vista, capitulos, controles), pantalla], className="modelos")
