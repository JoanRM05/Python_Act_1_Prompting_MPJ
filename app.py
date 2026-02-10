from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import torch

# -------------------------
# Configuración del Modelo
# -------------------------
MODEL_NAME = "microsoft/phi-2"

print("Cargando modelo... esto puede tardar unos minutos (aprox. 5GB).")

# 1. Cargar el Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# 2. Cargar la Configuración con el parche para Phi-2
config = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
config.pad_token_id = tokenizer.pad_token_id

# 3. Cargar el Modelo
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    config=config,
    torch_dtype=torch.float32,
    trust_remote_code=True
)

# -------------------------
# Crear app Flask
# -------------------------
app = Flask(__name__)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_input = data.get("message", "")

    if user_input.strip() == "":
        return jsonify({"response": "Escribe un mensaje."})

    # --- DISEÑO DEL PROMPT  ---
    system_instruction = (
        "Rol: Tutor Experto en Python. "
        "Objetivo: Explicar errores de programación para principiantes. "
        "Normas: Sé breve y amable. Identifica el error, explica la causa y da la corrección. "
        "Formato de salida: "
        "Error: [Tipo de error] | "
        "Explicación: [Por qué falla] | "
        "Corrección: [Código corregido]"
    )
    
    # Formato específico para que Phi-2 entienda la instrucción
    formatted_prompt = f"Instruct: {system_instruction}\nPregunta del alumno: {user_input}\nOutput:"

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=100, 
            temperature=0.3, # Baja para evitar alucinaciones
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    response_full = tokenizer.decode(output[0], skip_special_tokens=True)
    
    # Limpiamos para obtener solo la respuesta generada después de "Output:"
    if "Output:" in response_full:
        response_clean = response_full.split("Output:")[-1].strip()
    else:
        response_clean = response_full[len(formatted_prompt):].strip()

    return jsonify({"response": response_clean})

if __name__ == "__main__":
    print("\n--- SERVIDOR ACTIVO EN http://127.0.0.1:5000 ---")
    app.run(debug=False, port=5000)