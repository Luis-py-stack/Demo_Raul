import streamlit as st
import os
import base64
import re
from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
import warnings

warnings.filterwarnings("ignore")

# Define state types
class EstadoAgenteConstruccion(TypedDict):
    imagen_base64: str
    preguntas_actuales: str
    plano_svg: str

def codificar_imagen(uploaded_file) -> str:
    """Codifica un archivo subido en Streamlit a base64."""
    return base64.b64encode(uploaded_file.getvalue()).decode('utf-8')

def instanciar_llm(modelo: str, temperatura=0.2):
    return ChatGoogleGenerativeAI(model=modelo, temperature=temperatura)

def extraer_texto(contenido):
    """Garantiza que la salida del LLM sea siempre un String."""
    if isinstance(contenido, str):
        return contenido
    elif isinstance(contenido, list):
        return "".join([item.get("text", "") if isinstance(item, dict) else str(item) for item in contenido])
    return str(contenido)

def nodo_generar_preguntas(estado: EstadoAgenteConstruccion):
    modelo_vlm = st.session_state.get("modelo_vlm", "gemini-3-flash-preview")
    llm = instanciar_llm(modelo_vlm, temperatura=0.4)

    prompt_texto = (
        "Eres un Arquitecto e Ingeniero Civil experto. Analiza la imagen de la construcción proporcionada.\n"
        "Tu objetivo es crear un cuestionario exhaustivo que el levantador (surveyor) usará para entrevistar al cliente.\n"
        "DEBES incluir preguntas basadas en el país de México sobre:\n"
        "- Mecánica y tipo de suelo.\n"
        "- Requerimientos estructurales y de espacio.\n"
        "- Presupuesto y tiempos.\n"
        "- Normativas aplicables y servicios (agua, luz, drenaje).\n\n"
    )

    mensaje = HumanMessage(
        content=[
            {"type": "text", "text": prompt_texto},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{estado['imagen_base64']}"}}
        ]
    )

    respuesta = llm.invoke([mensaje])
    texto_limpio = extraer_texto(respuesta.content)

    return {"preguntas_actuales": texto_limpio}

def nodo_generar_plano(estado: EstadoAgenteConstruccion):
    modelo_vlm = st.session_state.get("modelo_vlm", "gemini-3-flash-preview")
    llm = instanciar_llm(modelo_vlm, temperatura=0.1)

    prompt_texto = (
        "Actúa como un dibujante CAD y Arquitecto. Observa la imagen de la construcción.\n"
        "Genera un plano esquemático 2D (vista en planta o vista frontal, lo que mejor aplique según la foto) utilizando ÚNICA Y EXCLUSIVAMENTE código vectorial <svg>.\n"
        "REGLAS:\n"
        "1. Usa proporciones lógicas basadas en lo que ves (puertas, ventanas, muros, columnas).\n"
        "2. Incluye cotas (dimensiones aproximadas en metros), textos indicativos (ej. 'Acceso Principal', 'Área de Trabajo') y ejes estructurales.\n"
        "3. Usa estilos profesionales: líneas negras finas, fondos claros, grosores de muro diferenciados.\n"
        "4. Devuelve el código empezando por <svg> y terminando por </svg>. NO uses markdown alrededor del código, solo el raw HTML/SVG."
    )

    mensaje = HumanMessage(
        content=[
            {"type": "text", "text": prompt_texto},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{estado['imagen_base64']}"}}
        ]
    )

    respuesta = llm.invoke([mensaje])
    texto_limpio = extraer_texto(respuesta.content)

    match = re.search(r'(<svg.*?</svg>)', texto_limpio, re.IGNORECASE | re.DOTALL)
    codigo_svg = match.group(1) if match else texto_limpio

    return {"plano_svg": codigo_svg}

def construir_grafo():
    flujo = StateGraph(EstadoAgenteConstruccion)
    flujo.add_node("generar_preguntas", nodo_generar_preguntas)
    flujo.add_node("generar_plano", nodo_generar_plano)

    flujo.set_entry_point("generar_preguntas")
    flujo.add_edge("generar_preguntas", "generar_plano")
    flujo.add_edge("generar_plano", END)

    return flujo.compile()

def main():
    st.set_page_config(page_title="Agente IA de Construcción", page_icon="🏗️", layout="wide")

    # --- SIDEBAR ---
    with st.sidebar:
        st.title("⚙️ Configuración")
        api_key = st.text_input("Ingresa tu GOOGLE_API_KEY", type="password")
        modelo_seleccionado = st.selectbox(
            "Selecciona el modelo",
            ["gemini-3-flash-preview", "gemini-1.5-pro"],
            index=0
        )
        st.session_state["modelo_vlm"] = modelo_seleccionado

    # --- MAIN AREA ---
    st.title("🏗️ Agente de IA para Análisis de Construcción")
    st.markdown(
        """
        Sube una fotografía de un terreno o una obra en construcción.
        Nuestro Agente de Inteligencia Artificial analizará la imagen para generar:
        1. **Un cuestionario técnico exhaustivo** para el cliente.
        2. **Un plano arquitectónico esquemático** en formato vectorial (SVG).
        """
    )

    if not api_key:
        st.warning("⚠️ Por favor, ingresa tu GOOGLE_API_KEY en la barra lateral para continuar.")
        st.stop()
    else:
        os.environ["GOOGLE_API_KEY"] = api_key

    uploaded_file = st.file_uploader("Sube una imagen de la construcción", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Imagen Subida", use_container_width=True)

        if st.button("🚀 Generar Análisis y Plano", type="primary"):
            agente = construir_grafo()
            estado_inicial = {
                "imagen_base64": codificar_imagen(uploaded_file),
                "preguntas_actuales": "",
                "plano_svg": ""
            }

            # Procesamiento con st.status
            with st.status("Procesando la imagen...", expanded=True) as status:
                st.write("🔄 Analizando imagen y redactando preguntas...")
                # We can't directly intercept langgraph nodes easily for streaming updates without custom callbacks or async,
                # but we can just run the graph and let it complete, the status will show "Procesando la imagen..."
                try:
                    resultado_final = agente.invoke(estado_inicial)
                    status.update(label="¡Proceso completado!", state="complete", expanded=False)

                    st.success("Análisis y plano generados exitosamente.")

                    st.header("📋 Cuestionario para el Levantamiento")
                    st.markdown(resultado_final["preguntas_actuales"])

                    st.header("📐 Plano Esquemático")
                    codigo_svg = resultado_final["plano_svg"]

                    # Render SVG
                    st.components.v1.html(codigo_svg, height=600, scrolling=True)

                    # Download button
                    st.download_button(
                        label="⬇️ Descargar Plano en SVG",
                        data=codigo_svg,
                        file_name="plano_generado.svg",
                        mime="image/svg+xml"
                    )
                except Exception as e:
                    status.update(label="Error en el procesamiento", state="error")
                    st.error(f"Ocurrió un error: {e}")

if __name__ == "__main__":
    main()
