import torch
import os
import threading
import colorama
from colorama import Fore, Style
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from config import BERT_MODEL_DIR, USE_NORMALIZED_TEXT_FOR_CLASSIFICATION

colorama.init(autoreset=True)

# --- GLOBAL SHARED STATE (Singleton Pattern) ---
# This ensures we load the model only ONCE for all 4 workers.
_SHARED_MODEL = None
_SHARED_TOKENIZER = None
_LOAD_LOCK = threading.Lock()  # Prevents threads from fighting during load
_INFERENCE_LOCK = threading.Lock()  # Serializes BERT inference (not thread-safe)

class RiskProfiler:
    def __init__(self):
        global _SHARED_MODEL, _SHARED_TOKENIZER
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Check if model is already loaded
        if _SHARED_MODEL is None:
            with _LOAD_LOCK:
                # Double-check inside lock to be sure
                if _SHARED_MODEL is None:
                    self._load_model()
        
        # Assign shared instances to self
        self.model = _SHARED_MODEL
        self.tokenizer = _SHARED_TOKENIZER

    def _load_model(self):
        global _SHARED_MODEL, _SHARED_TOKENIZER
        
        if os.path.exists(BERT_MODEL_DIR):
            try:
                print(f"{Fore.CYAN}[AI] Loading Medical BERT from disk (One-time setup)...{Style.RESET_ALL}")
                
                # Load Tokenizer
                tokenizer = DistilBertTokenizer.from_pretrained(BERT_MODEL_DIR)
                
                # Load Model
                model = DistilBertForSequenceClassification.from_pretrained(BERT_MODEL_DIR)
                model.to(self.device)
                model.eval() # Set to inference mode
                
                # Save to global variables
                _SHARED_TOKENIZER = tokenizer
                _SHARED_MODEL = model
                
                print(f"{Fore.GREEN}[AI] Medical BERT Loaded Successfully on {self.device}.{Style.RESET_ALL}")
            except Exception as e:
                print(f"{Fore.RED}[Error] Failed to load BERT: {e}{Style.RESET_ALL}")
        else:
            print(f"{Fore.YELLOW}[Warning] Model not found at {BERT_MODEL_DIR}. Using Keywords.{Style.RESET_ALL}")

    def analyze(self, text):
        """
        Input: Transcript text
        Output: (Risk_Level, Confidence/Reason)
        """
        if not text: return "LOW", "No Input"

        # Apply normalization if enabled in config
        analysis_text = text
        if USE_NORMALIZED_TEXT_FOR_CLASSIFICATION:
            try:
                from whisper.normalizers import EnglishTextNormalizer
                normalizer = EnglishTextNormalizer()
                analysis_text = normalizer(text)
            except:
                analysis_text = text.lower()  # Fallback to simple lowercasing

        # 1. BERT Inference (Using Shared Model with Lock)
        if self.model and self.tokenizer:
            try:
                # Lock for thread-safe BERT inference
                with _INFERENCE_LOCK:
                    # Tokenize
                    inputs = self.tokenizer(analysis_text, return_tensors="pt", truncation=True, padding=True, max_length=512)
                    # Move inputs to same device as model
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                    with torch.no_grad():
                        outputs = self.model(**inputs)
                    
                    # Convert logits to probabilities
                    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                    predicted_id = torch.argmax(probs, dim=-1).item()
                    confidence = probs[0][predicted_id].item()

                # Map ID to Label (Ensure this matches your training!)
                labels = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}
                risk = labels.get(predicted_id, "LOW")

                return risk, f"BERT Confidence: {confidence:.2f}"
            except Exception as e:
                # If BERT crashes for any reason, fall back silently to keywords
                # print(f"BERT Error: {e}") 
                pass

        # 2. Fallback (Keywords)
        text_lower = analysis_text.lower() if not USE_NORMALIZED_TEXT_FOR_CLASSIFICATION else analysis_text
        if any(x in text_lower for x in ["heart", "chest", "breath", "unconscious", "bleeding"]):
            return "HIGH", "Keyword Fallback"
        if any(x in text_lower for x in ["pain", "vomit", "fever", "dizzy"]):
            return "MEDIUM", "Keyword Fallback"
        return "LOW", "Routine"