import torch

# Patch temporanea per PyTorch < 2.6
for i in range(1, 8):
    if not hasattr(torch, f'int{i}'):
        setattr(torch, f'int{i}', torch.int8)

from unsloth import FastLanguageModel

max_seq_length = 2048

# Domande prese esattamente dal tuo file JSONL
domande_test = [
    "Inizializza il logger aziendale per registrare un errore critico nel modulo pagamenti.",
    "Scrivi la connessione al database Read-Only utilizzando il wrapper interno."
]

alpaca_prompt = """Di seguito è riportata un'istruzione che descrive un task aziendale, accompagnata da un input che fornisce ulteriore contesto. Scrivi una risposta che completi adeguatamente la richiesta.

### Istruzione:
{}

### Input:
{}

### Risposta:
{}"""

def interroga_modello(modello_corrente, tokenizer_corrente, domande):
    # Abilita la modalità inferenza di Unsloth (raddoppia la velocità di generazione)
    FastLanguageModel.for_inference(modello_corrente)
    
    for domanda in domande:
        print(f"\nDomanda: {domanda}")
        inputs = tokenizer_corrente(
        [
            alpaca_prompt.format(domanda, "", "")
        ], return_tensors = "pt").to("cuda")

        outputs = modello_corrente.generate(**inputs, max_new_tokens = 128, use_cache = True)
        risposta = tokenizer_corrente.batch_decode(outputs, skip_special_tokens=True)[0]
        
        # Estrae solo la parte generata dopo "### Risposta:"
        risposta_pulita = risposta.split("### Risposta:\n")[-1]
        print(f"Risposta Generata:\n{risposta_pulita}\n")
        print("-" * 50)

# =================================================================
# FASE 1: TEST MODELLO BASE (NON ADDESTRATO)
# =================================================================
print(">>> CARICAMENTO MODELLO BASE (VERGINE) <<<")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen2.5-Coder-7B-Instruct",
    max_seq_length = max_seq_length,
    dtype = None,
    load_in_4bit = True,
)

print("\n--- RISPOSTE DEL MODELLO BASE ---")
interroga_modello(model, tokenizer, domande_test)

# =================================================================
# FASE 2: TEST MODELLO CON FINE-TUNING AZIENDALE
# =================================================================
print("\n>>> INIEZIONE DEGLI ADAPTER LORA AZIENDALI... <<<")
# Questo comando carica le tue regole aziendali sovrascrivendo i percorsi neurali del modello base
model.load_adapter("qwen-modello-aziendale")

print("\n--- RISPOSTE DEL MODELLO ADDESTRATO ---")
interroga_modello(model, tokenizer, domande_test)