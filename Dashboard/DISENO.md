# Sistema de diseño de la app de fuga de clientes

> Fuente única: el bloque `:root` de `assets/estilos.css`. `tokens.py` lo lee y da a Python los roles (`ROL`, `VAR`);
> `ui.py` arma con ellos la plantilla de Plotly y los componentes; las páginas (`paginas/*.py`) solo componen esas piezas y
> esos roles. `verificar_estilo.py` comprueba todo lo de abajo, en el código y en el navegador.
>
> Procedencia: los componentes vienen del laboratorio Dash del Data Challenge (proyecto Sobusa). La identidad visual (§1 a
> §3) se rehízo para la sustentación del proyecto final: minimalista, con un solo acento, y pensada para exponer.

## 1. Dirección: minimalista, un solo acento, una idea por pantalla

Tres decisiones gobiernan el resto:

- **El contenido manda.** Página gris muy claro (`#f5f5f7`) y tarjetas blancas planas, sin borde ni sombra: la tarjeta se
  separa por el color, no por un adorno. Lo anidado dentro de una tarjeta lleva un borde fino.
- **Un solo acento.** El azul es el único color de la interfaz (enlaces, botón principal, foco del teclado, la serie en
  foco). El resto es tinta casi negra y grises. La paleta entera son cinco colores (§2).
- **Una idea por pantalla, y en orden.** Una página larga se muestra por **capítulos**: un índice lateral numerado y un
  solo capítulo a la vista (§8). Las secciones y los capítulos van en el orden de la sustentación; quien expone no se
  desplaza buscando: pulsa «Siguiente».

De ahí salen las piezas:

- **barra superior** translúcida y fija, de 56 px: logo y «Fuga de clientes» a la izquierda, las secciones (Contexto, EDA
  y Modelos, las tres de la guía, y Conclusiones) en un **control segmentado** en el centro (la activa, en blanco) y, a
  la derecha, «Modelo en vivo» y el botón **«Sustentación»**, que abre la guía de la exposición (§8);
- **índice lateral** de la sección, a la izquierda: los controles de la pantalla y la lista de subsecciones (§8);
- **título de pantalla** grande en seminegrita (la pregunta, de 40 a 56 px) y el subtítulo que la responde con la cifra;
- **controles** (tarea, modelo) en píldoras grises con el segmento elegido en blanco. En una pantalla con capítulos van
  arriba del índice lateral, que es lo que queda a la vista al bajar;
- cada tarjeta con su título a 20 px en seminegrita y el **botón redondo «…»** (abre la tabla gemela y las fuentes);
- **cifras grandes** en seminegrita (44 px; la protagonista hasta 68 px), lo secundario en gris;
- **gráficos planos**: la serie en foco, sólida; las demás de su familia, «suaves» (el mismo color aclarado y con contorno
  fino). Sin tramas, degradados ni sombras. La tarjeta de lectura («insight») es una losa de grafito con texto blanco.

Por debajo de 760 px la barra superior ocupa dos filas (marca y botón arriba, secciones debajo). Por debajo de 1100 px el
índice lateral pasa arriba del contenido y se abre con el botón «Índice».

Tipografía: la del sistema en los equipos de Apple (SF Pro) y, en los demás, **Inter** (SIL Open Font License 1.1;
«Copyright (c) 2016 The Inter Project Authors»), variable, en `assets/fuentes/` (`InterVariable.woff2` y la licencia en
`OFL.txt`), declarada con `@font-face` y `font-display: swap`: funciona sin internet.

## 2. Colores por rol

La paleta son **cinco colores**: azul (acento y modelo en foco), naranja (los rivales), gris (la base y el contexto),
tinta casi negra (el texto y lo observado) y blanco. Los tintes claros y los tres colores de estado no son series.

Cada entidad tiene un rol y su color es el mismo en todas las pantallas. Nunca se escribe un color en `paginas/*.py`: el
color entra como `ui.traza(rol, forma)`, `ui.ROL[rol]`, `ui.VAR[rol]`, `ui.fuente_svg(rol, paso)` o una clase del CSS.

| Rol (`ui.ROL[…]`) | Qué es en esta app | Token | Hex | Cómo se dibuja |
|---|---|---|---|---|
| `modelo` | el modelo en foco: el modelo original, BDL, en las vistas de los diez modelos y en la suya (`D.ROL_MODELO`); la EBM en las vistas de su grupo y en la mitad del Entregable 3 de la comparación (`D.ROL_VISTA_EBM`). La leyenda dice cuál es | `--serie-modelo` | `#0071e3` | sólida cuando es la serie en foco; suave (azul claro con contorno) para lo demás de su familia |
| `rival` | los benchmarks de la parte alta de la tabla: la EBM, LightGBM, XGBoost, Random Forest y el árbol de decisión (en las vistas de la EBM, los modelos de árboles con los que empata y, si aparece, BDL) | `--serie-rival` | `#e8590c` | barras suaves o sólidas en naranja; línea naranja |
| `base` | modelos lineales, k-NN, Naive Bayes y la Entrega 2 | `--serie-base` | `#86868b` | barras suaves en gris; línea gris **a trazos** |
| `real` | lo observado | `--serie-real` | `#1d1d1f` | línea de 2,5 px, puntos o barras |
| `contexto` | el contexto (el azar, lo que rodea) | `--serie-contexto` | `#c7c7cc` | línea fina o barras; 1,7:1 sobre la tarjeta: siempre con rótulo o tabla |
| `modelo_tinte` · `rival_tinte` · `base_tinte` | fondo de las bandas de cada familia | `--serie-…-tinte` | `#d6e8fb` · `#fde3d3` · `#e8e8ed` | nunca una serie por sí solos; el azul claro es también el fondo de los aciertos de la matriz de confusión |
| `bien` · `atencion` · `critico` | estados | `--bien` · `--atencion` (`--atencion-texto`) · `--critico` | `#1b7a3a` · `#9a5b00` (`#865000`) · `#c4001d` | solo estados, siempre icono + palabra; nunca una serie |

El orden fijo de la leyenda es `modelo`, `rival`, `base`, `real`, `contexto` (`tokens.SERIES`). `--franja` es el azul al
8 % (banda de foco o de rango). El acento tiene dos pasos: `--acento-relleno #0071e3` para rellenos (botón principal,
series, foco) y `--acento #0066cc`, un paso más oscuro, para texto y enlaces (5,6:1 sobre blanco). Varios rivales o varios
modelos de la base en un mismo gráfico comparten color: se distinguen por la forma, por un rótulo directo o en una tabla;
no hay una paleta de cuatro tonos para categorías sin rol (balanceo, optimizador).

Neutros: página `--fondo #f5f5f7`, tarjeta `--superficie #ffffff`, grupo de píldoras `--superficie-2 #e8e8ed`, borde
`--linea #e5e5ea` (`--linea-fuerte #d2d2d7`), texto `--tinta #1d1d1f`, `--tinta-2 #424245`, `--tinta-3 #68686d` (4,5:1
también sobre las píldoras grises), `--tinta-tenue #86868b` (solo texto de 24 px o más), rejilla `#ededf0`.

**Azul y naranja** son el par que mejor se distingue con daltonismo; el gris de la base va además con otra forma (línea a
trazos, barra suave). Contraste de texto: `verificar_estilo.py` comprueba cada par de texto y fondo con su mínimo (4,5:1;
3:1 para texto de 24 px o más y marcas). La validación de la paleta con `validate_palette.js` (daltonismo, ΔE) no se ha
vuelto a correr con estos colores: el verificador la omite y lo dice si no encuentra `node`.

## 3. Escala

Letra: `--t-xs 12` · `--t-s 14` · `--t-m 16` (texto) · `--t-l 20` (título de tarjeta) · `--t-xl 24` · `--t-2xl 32`
(título de sección, matriz, cifras que acotan) · `--t-3xl 40–56` (título de pantalla) · `--t-cifra 44` · `--t-hero 52–68`.
Pesos: 600 en títulos y cifras (`--peso-titulo`, `--peso-cifra`), 500 en pestañas, chips y botones, 400 en el texto; nunca
700. **Hasta 8 tamaños por pantalla** (el de 12 px se cuela con facilidad: las ayudas de los campos van a 14).
Radios: 3 (puntos), 8, 12 (anidados), 18 (tarjetas), 20, píldora. Sombras: las tarjetas no llevan; `--sombra-4` en el
segmento elegido, `--sombra-3` en el panel «…», la lista del desplegable y el panel de la guía, `--sombra-flotante` en la
barra de la guía. Espaciado en pasos de 8 con medio paso (`--e-1` … `--e-9`). Ancho total: 1320 px, de los que 236 son
del índice lateral.

## 4. Componentes (`ui.py`)

Estructura de la pantalla
- `pantalla(hijos, capitulos=True)` → `encabezado(titulo, subtitulo, controles, respuesta, pantalla=id)` (o
  `arriba(cabecera(…), controles, respuesta)`): la pregunta (h1) a la izquierda, el subtítulo que la responde con la
  cifra y los controles a la derecha, cada uno en su píldora gris. Con dos capítulos o más arma el índice lateral
  (`lateral`) y el pie «Anterior · Siguiente» (§8).
- `seccion(titulo, hijos, subtitulo, fuentes, controles, id, intro, corto)`: h2 con el mensaje; `corto` es su rótulo en
  la barra de capítulos (una o dos palabras). `rejilla(hijos, "2-1" | "1-2" |
  "1-1" | "3")`: el tablero de tarjetas (una columna por debajo de 900 px).
- `tarjeta(cuerpo, titulo=…, subtitulo=…, detalles=…, fuentes=…)` / `bloque(titulo, cuerpo, detalles=…)`: tarjeta (h3) con
  «…» si hay detalles o fuentes. `parrafo`, `nota`, `pie`, `fuentes`, `desplegable`, `destino` / `destinos`.
- Encabezados sin saltos: h1 (pantalla) → h2 (sección, o uno con la clase `oculto`) → h3 (tarjeta o gráfico).

Cifras
- `cifra(etiqueta, valor, unidad, variacion, tono, nota, flecha=…, chip=…, tenue=…, mini=…)` y `cifras(…)`. `tenue=True`
  apaga el valor: la cifra de comparación.
- `heroe(etiqueta, valor, unidad, texto, saldos, lado, pie)`: la cifra protagonista, como mucho una por pantalla y siempre
  con las **dos cifras que la acotan**: `saldo(titulo, valor, definicion, unidad="", d=0, palabras=("a favor", "en contra"),
  extremo=None)`. También vale una `tarjeta(…, clase="heroe cifra--hero")` con las mismas partes, si hace falta título y «…».
- `antes_despues(etiqueta, hoy, plan, cambio, nota, plan_rotulo="Después", hoy_rotulo="Antes")` y `cambios(…)`: dos niveles
  comparados («Entrega 2» → «EBM» pasando los dos rótulos).
- `chip(texto, tipo)`, `chip_cambio(valor, texto, tono)` (▲/▼), `chip_valor(rotulo, valor)`.
- `barra_rayas(etiqueta, valor, fraccion, rol)` (barra de progreso plana: una probabilidad, la importancia de una variable), `puntos(cuentas, foco,
  rol)`, `tarjeta_insight(valor, titulo, texto)` (una por pantalla como mucho), `aviso(texto, tipo, titulo)`.
- `matriz(vp, fp, fn, vn, rotulos=None, id=None)`: matriz de confusión de dos por dos. Filas = lo que pasó («Riesgo alto
  real», «Riesgo bajo real»); columnas = lo que se hizo («Contactado», «No contactado»); cada celda con su nombre
  («acierto», «falsa alarma», «se escapa», «bien descartado») y los dos aciertos sobre el azul claro. Los números llegan ya
  formateados. Lleva `role="img"` con una etiqueta que dice las cuatro cifras.
- `ficha(pares, id=None)`: lista de pares rótulo–valor (los datos de un cliente).

Gráficos y tablas
- `grafico(id_o_fig, titulo, subtitulo, etiqueta, tabla, leyenda, nota, alto, id, fuentes=…)`: título-mensaje, leyenda
  HTML, lienzo con `role="img"` y, en el «…», la tabla gemela y las fuentes. Con un id, los callbacks escriben en
  `<id>-titulo`, `-sub`, `-leyenda`, `-tabla`, `-nota` (su contenido) y `-lienzo` (su `aria-label`); el contenedor es
  `<id>-figura`.
- `leyenda([(texto, rol, forma)])`: siempre en el orden fijo de los roles.
- `tabla(encabezados, filas, total, mejor, compacta, muestras, ocultar_movil, num, alta, id, mejor_texto="mejor")`: el mejor
  valor va **en negrita y en tinta** con la palabra «mejor» debajo (14 px, gris), nunca en el color de una serie: el
  mejor puede ser un rival.

Controles
- `segmentado(id, opciones, valor)` (2 a 6 opciones cortas), `casilla`, `control(rotulo, componente, ayuda)` (rótulo en
  línea), `boton` (el primario es la píldora azul), `boton_redondo`.
- `deslizador(id, rotulo, minimo, maximo, paso, valor, marcas, ayuda, persistir, valor_inicial_texto=None,
  updatemode="mouseup")`: el valor se muestra en `<id>-valor`; nace con `valor_inicial_texto` y lo mantiene un callback
  (`drag_value` + `value`). Con `updatemode="drag"` recalcula mientras se arrastra (el simulador).
- `campo_numero(id, valor, minimo, maximo, paso, rotulo=None, ayuda=None, persistir=True)`: número en píldora, con el
  rótulo encima; avisa al salir del campo o con Intro.
- `selector(id, opciones, valor, rotulo=None, buscar=False, persistir=True, placeholder=None)`: desplegable de una sola
  elección para listas largas (un cliente, una variable), con sus textos en español; con rótulo va encima, sin él se pone
  en línea con `control`.
- El esqueleto de un simulador son clases del CSS: `laboratorio` (panel de 320 px + resultados; por debajo de 1200 px una
  columna, con el panel debajo), `panel-parametros`, `panel__cab`, `panel__titulo`, `panel__grupo`, `resultados`,
  `estado-calculo` y `chips`.

Reglas de disposición en `estilos.css`: `.tarjeta` y `.grafico` llevan `align-content: start` (el alto que sobra en una
fila queda abajo, no entre sus partes); las dos cifras que acotan a la protagonista comparten filas con `subgrid`; por
debajo de 420 px las celdas de las tablas tienen menos relleno lateral.

Prefijos reservados para los `id` de cada página: Inicio `in-`, Datos `da-`, Modelo `mo-`, Cliente `cl-`, Campaña `ca-`,
Comparación `co-`, Robustez `ro-`, Errores `er-`, Límites `li-`. Los de la barra son `nav-0` … `nav-8`; los del esqueleto,
`url` y `contenido`.

Piezas del recorrido (en `app.py` y `assets/estilos.css`, no en las páginas):

- **Pie «Siguiente»**: `app.py` añade al pie de cada pantalla el enlace a la que sigue en `NAV` (en la última, la vuelta al
  inicio). Las páginas no ponen el suyo.
- **Clase `pegada`**: una tarjeta de controles con esa clase se queda a la vista bajo la barra mientras se recorre lo que
  mueve (solo desde 1101 px de ancho y 640 px de alto, y solo en las pantallas sin capítulos).
- **Enlaces internos**: `.seccion`, `.tarjeta` y `.grafico` llevan `scroll-margin-top`, así que un enlace a `#id` deja la
  pieza debajo de la barra y no tapada por ella.
- **Página 404**: `paginas/not_found_404.py` (Dash la busca por ese nombre) lista las pantallas en castellano.
- **Nombres en frases**: `datos_app.en_frase(modelo)` da el nombre con su artículo («la regresión logística», «el árbol de
  decisión»); en rótulos, tablas y leyendas va `datos_app.NOMBRE_MODELO`.

## 5. Gráficos

Plantilla `fuga` (se aplica sola con `import ui`): la letra de la app, rótulos de los ejes en `--tinta-3`, rejilla muy clara, sin
títulos de eje (la unidad con `unidad_eje`), etiqueta flotante en píldora blanca con borde fino, separadores `,.` y el
menos «−» en el texto ya formateado. Formas por rol con `traza(rol, forma)`: `foco` / `barra` (sólida), `rayada` (la barra
«suave»: el color del rol aclarado y con contorno fino; conserva el nombre de cuando llevaba rayas), `linea`, `gruesa`
(2,5 px), `trazos`, `punteada`, `escalon`, `escalon_rayado` (escalón con relleno claro), `area`, `punto`. Sin forma, cada rol trae la suya: `modelo`, `rival` y `contexto` en línea, `base` a trazos, `real` gruesa.
Ayudas: `barras_foco(rol, categorias, foco)` (una columna sólida, las demás suaves), `banda_foco`, `etiquetas_columnas`,
`hover` y `hover_texto` (el texto ya formateado en `customdata`), `linea_cero`, `referencia` (sólida de 1 px), `banda`
(un intervalo), `franja`, `ancho_barra`, `figura_vacia`, `fuente_svg`.

Métricas y probabilidades entre 0 y 1 (la plantilla trae enteros en el eje y):
- `formato_eje(fig, eje="y", d=2, sufijo="")` fija los decimales con coma y un sufijo opcional (« %»);
- `marcas(lo, hi, paso)` da las marcas en es-CO y deduce los decimales del paso (0,25 → dos; 0,5 → uno; 5 → ninguno);
- `paso_redondo(tope)` elige un paso redondo también por debajo de 1 (0,87 → 0,5; 0,06 → 0,02);
- `ui.num(x)` redondea a entero si no se le dan decimales: en esta app se pasan siempre (`ui.num(0.8289, 4)`);
- `ui.pct(x)` recibe una **fracción** (`ui.pct(0.2573)` → «25,7 %»); los números salen de `formato.py`.

Reglas: un solo eje y; leyenda HTML cuando hay dos series o más (un gráfico de un solo rol no la lleva: lo nombra el
título); **gris y naranja nunca con la misma forma**; las barras suaves y las bandas salen solo de `ui.py`; referencias sólidas de
1 px, nunca a trazos; la cascada es `go.Bar` con `base`; sin curvas suavizadas; tabla gemela en el «…» de cada gráfico;
el título de un gráfico dice la conclusión con su cifra.

## 6. Reglas que no cambian

- Las cifras salen de `datos/`: ninguna se escribe a mano en una página, y cada tarjeta dice de qué archivo sale en su «…».
- Formato es-CO en todo, también en Plotly: miles con «.», decimales con «,», menos «−».
- El color solo codifica significado; verde, ámbar y rojo no son series. Los estados van siempre con icono y palabra, y el
  tono de una diferencia (verde o rojo) solo cuando su sentido es inequívoco.
- La cifra grande va con lo que la acota: una protagonista por pantalla como mucho, y con sus dos cifras al lado. Si son
  los bordes de un rango, se presentan como tales (chip neutro), no como un resultado en rojo.
- Cada pantalla abre con su pregunta (h1) y un subtítulo que la responde con la cifra. Un control nunca va a la derecha del
  título de una tarjeta.
- Lo que falla se dice en un aviso; no rompe la pantalla ni inventa datos. Un canje o un límite va en un aviso a la vista,
  nunca escondido en un desplegable.
- Solo modo claro. Fuente incluida: la app funciona sin internet.
- Del disco solo se sirven tres PDF del proyecto, por lista blanca (`/documento/informe`, `/documento/metodologia`,
  `/documento/resultados`), y solo si están junto a la carpeta de la app.

## 7. Verificación

    python verificar_estilo.py                 en el código: contraste, roles, CSS sin literales, Python sin colores ni
                                               tamaños, construcciones prohibidas, cifras a mano en las páginas, paleta
    python verificar_estilo.py --vivo 8061     además, en Edge sin interfaz (Playwright), con la app corriendo en ese puerto

En vivo revisa las pantallas a 1366 y a 400 px: consola sin errores, hasta 8 tamaños de letra y todos de la escala,
pesos 400, 500 y 600, cada color calculado dentro de la paleta, encabezados sin saltos, como mucho una cifra protagonista
(`.cifra--hero`) y, si la hay, con exactamente dos `.saldo` dentro, y nada que se salga a 400 px. Termina con código 1 si
algo falla. La app tiene que estar ya corriendo (`PORT=8061 python app.py`); el verificador no usa los puertos 8000, 8020
ni 8050. La parte en vivo necesita un Python con Playwright y Edge instalado; la paleta, `node` y la variable
`VALIDADOR_PALETA` con la ruta de `validate_palette.js` (si faltan, lo dice en una nota y sigue).

El CSS está escrito contra el DOM de **Dash 4.5.0** (segmentado, casilla, deslizador, campo y desplegable): con otra
versión mayor esos controles pueden perder el estilo sin dar error. Por eso `requirements.txt` fija `dash==4.5.0` y
`plotly==7.1.0`.

## Tres secciones, subnavegación y tablas (Tercer Entregable)

La barra fija de arriba tiene las tres secciones que pide la guía (Contexto, EDA, Modelos) y una cuarta, Conclusiones,
que cierra la sustentación. Modelos tiene un índice lateral en árbol (`paginas/modelos.py::indice`): las vistas en sus
grupos («Los diez modelos», «Modelo original: BDL» y «Anexo») y, bajo la vista abierta, sus capítulos; para lectores de
pantalla, la vista abierta dice «(vista actual)». Las vistas del grupo de la EBM llevan, bajo su cabecera, un aviso que dice que es un
benchmark y no el modelo original (`paginas/modelos.py::aviso_benchmark`).

La vista «Modelo original» escribe sus fórmulas con `dcc.Markdown(mathjax=True)`: en línea dentro de los párrafos y, las
largas, en un bloque con desplazamiento propio (`.tabla-marco`), para que no ensanchen la página en el teléfono. Los
nombres largos de pruebas y de funciones van en `html.Code`, que parte la palabra donde haga falta. Sus contenedores que
se rellenan por callback usan la clase `rejilla` (una columna que no se desborda), no `resultados`. Un bloque cuyo archivo
todavía no existe se muestra con `ui.aviso(…, "atencion", "Pendiente")`: qué falta, qué archivo lo traerá y quién lo
produce.

Las tablas interactivas (`dash_table.DataTable`: la tabla de líderes, el diccionario de variables, las de la EDA) van
dentro de `html.Div(className="tabla-datos")` y toman su estilo de `assets/tablas.css` (tokens del sistema; nada escrito
en la tabla). Todo se alinea a la izquierda; una columna cuyo id termina en `_num`, a la derecha con cifras tabulares. Con
filtros, `filter_options={"case": "insensitive"}`: el botón de mayúsculas se oculta. Sin paginación.

Las fórmulas van con `dcc.Markdown(..., mathjax=True)`; cada `$$` en su línea. El verificador en vivo ignora lo que hay
dentro de `mjx-container` (el MathML oculto para lectores de pantalla tiene tamaños propios).

## 8. Orden, índice lateral, capítulos y guía de la sustentación

**El orden es el de la exposición.** La barra superior tiene cuatro secciones, de izquierda a derecha: Contexto, EDA y
Modelos (las tres que pide la guía) y, al final, Conclusiones (`/conclusiones`), que cierra la sustentación con las
conclusiones, las limitaciones, la ética, el equipo y la guía. Dentro de cada sección las subsecciones van en el orden en
que se exponen, y el anexo de la EBM queda fuera del recorrido. Nunca hay que devolverse a una pantalla anterior: lo comprueba
`tests/test_app.py::test_el_dash_va_en_el_orden_de_la_sustentacion`.

**Lo esencial a la vista** (`ui.detalle` y `ui.plegar`). En cada capítulo queda a la vista solo lo que se dice en la
exposición y lo que la guía exige ver. El resto no se borra: va plegado en una fila discreta que se abre al pulsarla.
`ui.detalle(hijos, "rótulo")` pliega unas tarjetas al final de una sección; `ui.plegar(seccion, corto="Datos")` pliega una
sección entera y la deja en el capítulo de la que acompaña (en Contexto, el diccionario bajo «Datos»; las correcciones y
la búsqueda con dos fidelidades bajo «Metodología»). Un enlace a algo plegado lo abre y baja hasta él, y al abrirse sus
gráficos se ajustan. Como el contenido sigue en la página, las comprobaciones de cifras no cambian.

**Índice lateral** (`ui.lateral`). Cada sección tiene un solo índice, a la izquierda, que se queda a la vista al bajar:
arriba los controles de la pantalla (tarea, modelo) y debajo las subsecciones, en lista vertical y numeradas. La abierta va
en blanco. En Contexto, EDA y Conclusiones lista los capítulos de la página. En Modelos es un árbol: las vistas por grupo
(«Los diez modelos» y «Modelo original: BDL») y, colgando de la vista abierta, sus capítulos. Las seis vistas de la EBM son un
anexo: no están en el índice ni en el recorrido, y se llega a ellas desde Conclusiones › Equipo. Reemplaza las filas de botones apiladas (grupos, vistas y capítulos). Por debajo de
1100 px el índice pasa arriba y la lista se abre con el botón «Índice», que dice el capítulo abierto.

**Capítulos** (`ui.pantalla` y `assets/capitulos.js`). Una pantalla con dos capítulos o más muestra uno solo a la vez. El
rótulo de cada uno es el `corto` de su sección (`ui.seccion(…, corto="Datos")`); las secciones seguidas que comparten rótulo
forman un mismo capítulo (en Contexto, «Datos» reúne la formulación, las tablas y el diccionario). Cada capítulo tiene
dirección propia (`/eda#la-trampa`); un enlace a un `id` que está dentro de otro capítulo lo abre y baja hasta él. Al pie,
«Anterior» y «Siguiente» con el nombre del destino, la cuenta («3 de 8») y «Ver todo», que vuelve a la página completa. En
el último capítulo, «Siguiente» lleva a la pantalla que sigue en el recorrido (`app.RECORRIDO`). Las flechas izquierda y
derecha pasan de capítulo cuando el foco no está en un control. Sin JavaScript se ve el primer capítulo. El servidor
entrega todas las secciones: el guion solo decide cuál se ve, así que los callbacks no cambian.

**Guía de la sustentación** (`app.SUSTENTACION`, `app.guia()` y `assets/guia.js`). Las tres partes de la exposición y sus
paradas, en orden, están en `app.SUSTENTACION` como (nombre, ruta, capítulo). El botón «Sustentación» de la barra superior
abre una barra flotante, abajo, con la parte, la parada actual, la cuenta y los botones «Anterior» y «Siguiente»; el rótulo
del centro abre la lista de paradas por parte. Con la guía abierta, **Av Pág** y **Re Pág** (las teclas de un pasador de
diapositivas) pasan de parada. La guía recuerda en la sesión del navegador que está abierta y en qué parada va; si se
navega a mano hasta una parada, se pone en ella. En Conclusiones › Equipo, plegado, están las tres partes con sus tiempos y
dónde se ve cada criterio de la rúbrica. `tests/test_app.py` comprueba que cada parada existe.

### Láminas: cada capítulo, como su diapositiva

La sustentación se hace con las diapositivas, y el dash las acompaña: cada capítulo que se expone muestra lo mismo que su
diapositiva y nada más. `ui.seccion(titulo, hijos, lamina=[…])` deja a la vista el título (corto, el de la diapositiva) y la
lámina, y mete el subtítulo, la intro, `hijos` y las fuentes en **una sola fila plegada** («Ver el detalle», o el rótulo de
`resto=`). Nada se borró: todo lo que pide la guía sigue en la página, a un clic.

Piezas de una lámina (`ui.py`), todas con tamaños de la escala y sin estilos a mano:

- `ui.cifras_lamina([ui.dato(valor, texto, rotulo, foco=)], columnas)`: de dos a cinco fichas con el número grande y una
  línea debajo; `foco=True` pone una (solo una) en el azul del modelo.
- `ui.frase(texto)`: una oración en letra grande. `ui.remate(texto, titulo)`: la tarjeta oscura con el mensaje.
- `ui.pasos_lamina([(rótulo, título, texto)])`: fases o puntos numerados, en fila.
- `ui.escala_puntos([(rótulo, valor, posición, foco)])`: gráfico de puntos en HTML para cifras muy parecidas (los diez
  modelos de la tabla de líderes), donde una barra desde cero las dejaría iguales.
- Un gráfico o una tarjeta ya existentes también pueden ir en la lámina (la escalera del EDA, el veredicto).

Con un capítulo abierto, la cabecera de la pantalla se reduce a una línea, la «ceja» de la diapositiva (la pregunta de la
pantalla en mayúsculas pequeñas); la conservan completa la portada (`pantalla--portada`, el primer capítulo de Contexto) y
«Ver todo». Una pantalla sin capítulos la reduce con `clase="pantalla--ceja"` (tabla de líderes y predicción en vivo). En el
EDA los filtros globales quedan bajo la ceja, en una fila plegada.

Las cifras de una lámina salen de los datos, como todas: ninguna va escrita a mano. Dos pruebas lo cuidan:
`test_una_lamina_deja_a_la_vista_lo_de_la_diapositiva` y `test_los_capitulos_que_se_exponen_son_laminas` (cada parada de la
guía con capítulo cae en una lámina).
